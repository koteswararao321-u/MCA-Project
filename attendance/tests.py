import base64
import io
import json
import shutil
import tempfile
import zipfile
from datetime import date, datetime, time
from unittest.mock import patch

import cv2
import numpy as np
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from .models import (
    ApprovalRequest,
    Attendance,
    DeletedStudentLog,
    Student,
    SystemSettings,
    Teacher,
)

User = get_user_model()
TEMP_MEDIA = tempfile.mkdtemp()


def _make_blank_jpeg_data_url() -> str:
    img = np.zeros((120, 120, 3), dtype=np.uint8)
    ok, buf = cv2.imencode('.jpg', img)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode('ascii')
    return f"data:image/jpeg;base64,{b64}"


@override_settings(MEDIA_ROOT=TEMP_MEDIA)
class FaceAttendanceFlowchartTests(TestCase):
    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(TEMP_MEDIA, ignore_errors=True)
        super().tearDownClass()

    def setUp(self):
        self.admin_user = User.objects.create_superuser(
            username='admin_test',
            email='admin@test.com',
            password='strongpassword123',
        )
        self.teacher_user = User.objects.create_user(
            username='teacher_test',
            password='strongpassword123',
            is_staff=False,
            is_superuser=False,
        )
        self.teacher = Teacher.objects.create(
            user=self.teacher_user,
            teacher_id='TCH-101',
            name='Prof. Anitha',
            subject='AI & ML',
            class_maintained='MCA-II',
            phone='9876543210',
        )
        self.settings_obj = SystemSettings.get_settings()
        self.settings_obj.cutoff_time = time(10, 0)
        self.settings_obj.save()

        self.student = Student.objects.create(
            name='Koti',
            roll_number='21CS042',
            student_class='MCA-II',
            section='A',
            course='MCA',
            gender='Male',
            face_encoding=[0.1] * 128,
        )

    def test_dual_login_admin_and_teacher(self):
        # Unauthenticated redirects to login
        resp = self.client.get(reverse('dashboard'))
        self.assertEqual(resp.status_code, 302)

        # Teacher cannot log in via Admin Login tab
        resp = self.client.post(reverse('login'), {
            'login_role': 'admin',
            'username': 'teacher_test',
            'password': 'strongpassword123',
        })
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, 'Administrator privileges')

        # Teacher logs in via Teacher Login tab
        resp = self.client.post(reverse('login'), {
            'login_role': 'teacher',
            'username': 'teacher_test',
            'password': 'strongpassword123',
        })
        self.assertEqual(resp.status_code, 302)

        # Teacher cannot access Admin Approvals
        resp = self.client.get(reverse('admin_approvals'))
        self.assertEqual(resp.status_code, 302)

    def test_webcam_only_student_registration_rejects_file_upload(self):
        self.client.force_login(self.admin_user)
        upload = SimpleUploadedFile('photo.jpg', b'fake', content_type='image/jpeg')
        resp = self.client.post(reverse('student_create'), {
            'name': 'Priya',
            'roll_number': '21CS019',
            'student_class': 'MCA-II',
            'section': 'A',
            'course': 'MCA',
            'gender': 'Female',
            'webcam_photo': _make_blank_jpeg_data_url(),
            'photo': upload,
        })
        self.assertEqual(resp.status_code, 302)
        self.assertFalse(Student.objects.filter(roll_number='21CS019').exists())

        with patch('attendance.views.extract_face_encoding', return_value=([0.2] * 128, (10, 10, 50, 50))):
            resp = self.client.post(reverse('student_create'), {
                'name': 'Priya',
                'roll_number': '21CS019',
                'student_class': 'MCA-II',
                'section': 'A',
                'course': 'MCA',
                'gender': 'Female',
                'webcam_photo': _make_blank_jpeg_data_url(),
            })
        self.assertEqual(resp.status_code, 302)
        self.assertTrue(Student.objects.filter(roll_number='21CS019').exists())

    def test_scan_before_and_after_cutoff_already_marked_and_unknown(self):
        self.client.force_login(self.teacher_user)
        img_data = _make_blank_jpeg_data_url()

        # 1. Scan at 9:55 AM -> Present
        morning_dt = timezone.make_aware(datetime.combine(date.today(), time(9, 55)))
        with patch('attendance.views.timezone.localtime', return_value=morning_dt), \
             patch('attendance.views.detect_and_match_faces', return_value=[{
                 'bbox': [10, 10, 50, 50],
                 'matched': True,
                 'student_id': self.student.id,
                 'name': 'Koti',
                 'roll_number': '21CS042',
                 'confidence': 97.0,
             }]):
            resp = self.client.post(
                reverse('api_scan_frame'),
                data=json.dumps({'image': img_data}),
                content_type='application/json',
            )
            self.assertEqual(resp.status_code, 200)
            det = resp.json()['detections'][0]
            self.assertEqual(det['scan_state'], 'present_marked')
            self.assertIn('97.0% Match', det['message'])

            # 2. Second scan same day -> Already Marked
            resp2 = self.client.post(
                reverse('api_scan_frame'),
                data=json.dumps({'image': img_data}),
                content_type='application/json',
            )
            self.assertEqual(resp2.json()['detections'][0]['scan_state'], 'already_marked')

        # 3. Late scan after 10:00 AM for another student -> Directly Absent + Pending Late Entry Approval
        late_student = Student.objects.create(
            name='Rahul',
            roll_number='21CS028',
            student_class='MCA-II',
            section='B',
            course='MCA',
            gender='Male',
            face_encoding=[0.3] * 128,
        )
        late_dt = timezone.make_aware(datetime.combine(date.today(), time(10, 15)))
        with patch('attendance.views.timezone.localtime', return_value=late_dt), \
             patch('attendance.views.detect_and_match_faces', return_value=[{
                 'bbox': [10, 10, 50, 50],
                 'matched': True,
                 'student_id': late_student.id,
                 'name': 'Rahul',
                 'roll_number': '21CS028',
                 'confidence': 92.0,
             }]):
            resp3 = self.client.post(
                reverse('api_scan_frame'),
                data=json.dumps({'image': img_data}),
                content_type='application/json',
            )
            det3 = resp3.json()['detections'][0]
            self.assertEqual(det3['scan_state'], 'late_absent')
            self.assertTrue(ApprovalRequest.objects.filter(
                request_type=ApprovalRequest.TYPE_LATE,
                student=late_student,
                status=ApprovalRequest.STATUS_PENDING,
            ).exists())

        # 4. Unknown face -> saved as Unknown Person ApprovalRequest
        with patch('attendance.views.detect_and_match_faces', return_value=[{
            'bbox': [10, 10, 50, 50],
            'matched': False,
            'student_id': None,
            'name': 'Unknown',
            'roll_number': '',
            'confidence': 40.0,
        }]):
            resp4 = self.client.post(
                reverse('api_scan_frame'),
                data=json.dumps({'image': img_data}),
                content_type='application/json',
            )
            self.assertEqual(resp4.json()['detections'][0]['scan_state'], 'unknown')
            self.assertTrue(ApprovalRequest.objects.filter(request_type=ApprovalRequest.TYPE_UNKNOWN).exists())

    def test_reports_excel_pdf_and_admin_approvals_and_delete_log(self):
        self.client.force_login(self.admin_user)
        Attendance.objects.create(student=self.student, date=date.today(), status=Attendance.STATUS_PRESENT, match_percentage=97.0)

        # Report + Excel + PDF
        self.assertEqual(self.client.get(reverse('attendance_report')).status_code, 200)
        xlsx_resp = self.client.get(reverse('export_report_excel'))
        self.assertEqual(xlsx_resp.status_code, 200)
        self.assertTrue(xlsx_resp.content.startswith(b'PK'))

        pdf_resp = self.client.get(reverse('export_report_pdf'))
        self.assertEqual(pdf_resp.status_code, 200)
        self.assertTrue(pdf_resp.content.startswith(b'%PDF-1.4'))

        # Approval reject requires reason
        req = ApprovalRequest.objects.create(
            request_type=ApprovalRequest.TYPE_SMS,
            student=self.student,
            details='SMS test',
        )
        self.client.post(reverse('approval_action', args=[req.pk]), {'decision': 'Rejected', 'reason': ''})
        req.refresh_from_db()
        self.assertEqual(req.status, ApprovalRequest.STATUS_PENDING)

        self.client.post(reverse('approval_action', args=[req.pk]), {'decision': 'Rejected', 'reason': 'Parent already notified'})
        req.refresh_from_db()
        self.assertEqual(req.status, ApprovalRequest.STATUS_REJECTED)
        self.assertEqual(req.reason, 'Parent already notified')

        # Student delete requires reason and logs to DeletedStudentLog
        self.client.post(reverse('student_delete', args=[self.student.pk]), {'reason': ''})
        self.assertTrue(Student.objects.filter(pk=self.student.pk).exists())

        self.client.post(reverse('student_delete', args=[self.student.pk]), {'reason': 'Graduated'})
        self.assertFalse(Student.objects.filter(pk=self.student.pk).exists())
        self.assertTrue(DeletedStudentLog.objects.filter(roll_number='21CS042', reason='Graduated').exists())

    def test_present_list_and_one_click_zip_export(self):
        self.client.force_login(self.teacher_user)
        absent_student = Student.objects.create(
            name='Absent Student',
            roll_number='21CS099',
            student_class='MCA-II',
            section='B',
            course='MCA',
            gender='Female',
            face_encoding=[0.4] * 128,
        )
        Attendance.objects.create(
            student=self.student,
            date=date.today(),
            status=Attendance.STATUS_PRESENT,
            match_percentage=96.5,
        )
        Attendance.objects.create(
            student=absent_student,
            date=date.today(),
            status=Attendance.STATUS_ABSENT,
            remarks='Late after cutoff',
        )

        # Present List page only lists Present student
        resp = self.client.get(reverse('present_students'))
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, 'Koti')
        self.assertNotContains(resp, 'Absent Student')

        # Individual Present Excel and PDF
        xlsx_resp = self.client.get(reverse('export_present_excel'))
        self.assertEqual(xlsx_resp.status_code, 200)
        self.assertTrue(xlsx_resp.content.startswith(b'PK'))

        pdf_resp = self.client.get(reverse('export_present_pdf'))
        self.assertEqual(pdf_resp.status_code, 200)
        self.assertTrue(pdf_resp.content.startswith(b'%PDF-1.4'))

        # One-click ZIP contains both Excel and PDF
        zip_resp = self.client.get(reverse('export_present_zip'))
        self.assertEqual(zip_resp.status_code, 200)
        self.assertEqual(zip_resp['Content-Type'], 'application/zip')
        with zipfile.ZipFile(io.BytesIO(zip_resp.content), 'r') as zf:
            names = zf.namelist()
            date_str = date.today().isoformat()
            self.assertEqual(sorted(names), [
                f'present_list_{date_str}.pdf',
                f'present_list_{date_str}.xlsx',
            ])
            self.assertTrue(zf.read(f'present_list_{date_str}.xlsx').startswith(b'PK'))
            self.assertTrue(zf.read(f'present_list_{date_str}.pdf').startswith(b'%PDF-1.4'))

        # Report one-click ZIP also contains both Excel and PDF
        report_zip_resp = self.client.get(reverse('export_report_zip'))
        self.assertEqual(report_zip_resp.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(report_zip_resp.content), 'r') as zf:
            date_str = date.today().isoformat()
            self.assertEqual(sorted(zf.namelist()), [
                f'attendance_report_{date_str}.pdf',
                f'attendance_report_{date_str}.xlsx',
            ])

    def test_deepface_metrics_and_confusion_matrix(self):
        from .evaluation import compute_binary_confusion_matrix, compute_confusion_matrix

        cm = compute_confusion_matrix(
            y_true=[0, 0, 1, 1, 2],
            y_pred=[0, 1, 1, 1, 2],
            labels=['Alice', 'Bob', 'Unknown'],
        )
        self.assertEqual(cm['matrix'], [
            [1, 1, 0],
            [0, 2, 0],
            [0, 0, 1],
        ])
        self.assertEqual(cm['accuracy'], 80.0)

        bcm = compute_binary_confusion_matrix(
            is_known_true=[True, True, False, False],
            is_matched_pred=[True, False, True, False],
        )
        self.assertEqual((bcm['tp'], bcm['fn'], bcm['fp'], bcm['tn']), (1, 1, 1, 1))
        self.assertEqual(bcm['far'], 50.0)
        self.assertEqual(bcm['frr'], 50.0)

        fake_summary = {
            'model_name': 'DeepFace • Facenet CNN',
            'backbone': 'Facenet',
            'architecture_family': 'Inception-ResNet v1',
            'input_shape': '(160, 160)',
            'embedding_dim': 128,
            'total_layers': 450,
            'total_parameters': 22808144,
            'trainable_parameters': 22779280,
            'non_trainable_parameters': 28864,
            'layer_type_breakdown': [{'type': 'Conv2D', 'count': 132}],
            'layers': [{'index': 0, 'name': 'input_1', 'type': 'InputLayer', 'output_shape': '(None, 160, 160, 3)', 'config': '', 'params': 0, 'trainable': False}],
        }
        with patch('attendance.views.get_deepface_cnn_summary', return_value=fake_summary):
            self.client.force_login(self.teacher_user)
            self.assertEqual(self.client.get(reverse('deepface_metrics')).status_code, 200)
            api_resp = self.client.get(reverse('api_deepface_metrics'))
            self.assertEqual(api_resp.status_code, 200)
            self.assertEqual(api_resp.json()['embedding_dim'], 128)
            self.assertEqual(api_resp.json()['total_layers'], 450)
            # Non-admin POST redirects
            self.assertEqual(self.client.post(reverse('evaluate_deepface')).status_code, 302)

            self.client.force_login(self.admin_user)
            self.assertEqual(self.client.get(reverse('deepface_metrics')).status_code, 200)
