import base64
import json
import uuid
from datetime import date

import cv2
from django.contrib import messages
from django.contrib.auth import authenticate, get_user_model, login, logout
from django.core.files.base import ContentFile
from django.db import transaction
from django.db.models import Count, Q
from django.http import HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.http import require_POST

from .deepface_service import run_deepface_evaluation_from_db
from .decorators import admin_required, is_admin_user, is_teacher_user, login_role_required
from .evaluation import load_evaluation_report
from .exporters import build_attendance_pdf, build_attendance_xlsx, build_attendance_zip
from .face_engine import (
    DEEPFACE_DETECTOR_BACKEND,
    DEEPFACE_MODEL_NAME,
    EMBEDDING_DIM,
    SIMILARITY_THRESHOLD,
    decode_base64_image,
    detect_and_match_faces,
    extract_face_encoding,
    get_deepface_cnn_summary,
    get_model_dir,
)
from .forms import StudentWebcamForm, SystemSettingsForm, TeacherCreateForm
from .models import (
    ApprovalRequest,
    Attendance,
    DeletedStudentLog,
    Student,
    SystemSettings,
    Teacher,
)

User = get_user_model()


def _parse_date(date_str: str | None) -> date:
    if date_str:
        try:
            return date.fromisoformat(date_str)
        except ValueError:
            pass
    return timezone.localdate()


def _get_student_attendance_pct(student: Student) -> float:
    """Compute overall attendance percentage for a student across recorded days."""
    total_days = Attendance.objects.values('date').distinct().count()
    if total_days == 0:
        return 100.0
    present_days = Attendance.objects.filter(student=student, status=Attendance.STATUS_PRESENT).count()
    return round((present_days / total_days) * 100.0, 1)


def _build_report_rows(target_date: date, class_filter: str = '', search_query: str = '') -> list[dict]:
    """Build filtered attendance report rows with overall attendance %."""
    students_qs = Student.objects.all().order_by('roll_number', 'name')
    if class_filter and class_filter != 'All':
        students_qs = students_qs.filter(Q(student_class=class_filter) | Q(section=class_filter))
    if search_query:
        students_qs = students_qs.filter(
            Q(name__icontains=search_query) | Q(roll_number__icontains=search_query)
        )

    students = list(students_qs)
    day_records = {
        rec.student_id: rec
        for rec in Attendance.objects.filter(date=target_date).select_related('student')
    }
    total_days = Attendance.objects.values('date').distinct().count()
    present_counts = dict(
        Attendance.objects.filter(status=Attendance.STATUS_PRESENT)
        .values('student_id')
        .annotate(cnt=Count('id'))
        .values_list('student_id', 'cnt')
    )

    rows = []
    for student in students:
        rec = day_records.get(student.id)
        status = rec.status if rec else 'Absent'
        scan_time = timezone.localtime(rec.timestamp).strftime('%I:%M %p') if rec else '—'
        match_pct = f"{rec.match_percentage:.1f}%" if rec and rec.match_percentage else '—'
        remarks = rec.remarks if rec and rec.remarks else ('Not Present' if not rec else 'Present')

        if total_days == 0:
            overall_pct = 100.0
        else:
            p_cnt = present_counts.get(student.id, 0)
            overall_pct = round((p_cnt / total_days) * 100.0, 1)

        rows.append({
            'id': student.id,
            'name': student.name,
            'roll_number': student.roll_number,
            'student_class': student.student_class,
            'section': student.section,
            'course': student.course,
            'status': status,
            'scan_time': scan_time,
            'match_pct': match_pct,
            'remarks': remarks,
            'attendance_pct': overall_pct,
            'is_low': overall_pct < 75.0,
        })
    return rows


def login_view(request):
    """Dual Role Login Page: ADMIN LOGIN and TEACHER LOGIN."""
    if is_admin_user(request.user) or is_teacher_user(request.user):
        return redirect('dashboard')

    settings_obj = SystemSettings.get_settings()
    error_message = None
    if request.GET.get('error') == 'admin_only':
        error_message = 'Access restricted to Administrator accounts only.'
    elif request.GET.get('error') == 'role_required':
        error_message = 'Please log in with an Admin or Teacher account.'

    selected_role = request.POST.get('login_role', 'admin')

    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        password = request.POST.get('password', '')
        user = authenticate(request, username=username, password=password)

        if user is None:
            error_message = 'Invalid username or password.'
        elif selected_role == 'admin':
            if is_admin_user(user):
                login(request, user)
                return redirect(request.POST.get('next') or request.GET.get('next') or 'dashboard')
            error_message = 'This account does not have Administrator privileges.'
        elif selected_role == 'teacher':
            if is_teacher_user(user):
                login(request, user)
                return redirect(request.POST.get('next') or request.GET.get('next') or 'dashboard')
            error_message = 'This account is not registered as a Teacher.'

    return render(
        request,
        'attendance/login.html',
        {
            'error_message': error_message,
            'selected_role': selected_role,
            'cutoff_time_str': settings_obj.cutoff_time.strftime('%I:%M %p'),
        },
    )


def logout_view(request):
    """Log out Admin or Teacher and return to login page."""
    logout(request)
    return redirect('login')


@login_role_required
def dashboard(request):
    """Main Dashboard: Total, Present Today, Absent Today, Admin Set Time, Class-wise Bar & Pie Charts."""
    today = timezone.localdate()
    settings_obj = SystemSettings.get_settings()
    all_students = list(Student.objects.all())
    total_students = len(all_students)

    present_records = list(
        Attendance.objects.filter(date=today, status=Attendance.STATUS_PRESENT)
        .select_related('student')
        .order_by('-timestamp')
    )
    present_ids = {r.student_id for r in present_records}
    present_count = len(present_ids)
    absent_count = max(total_students - present_count, 0)

    # Class-wise / Section-wise stats for Bar Chart & Pie Chart
    section_stats: dict[str, dict] = {}
    for s in all_students:
        label = f"Section {s.section}"
        if label not in section_stats:
            section_stats[label] = {'present': 0, 'absent': 0, 'total': 0}
        section_stats[label]['total'] += 1
        if s.id in present_ids:
            section_stats[label]['present'] += 1
        else:
            section_stats[label]['absent'] += 1

    chart_labels = sorted(section_stats.keys())
    chart_present = [section_stats[k]['present'] for k in chart_labels]
    chart_absent = [section_stats[k]['absent'] for k in chart_labels]
    chart_totals = [section_stats[k]['total'] for k in chart_labels]

    recent_logs = Attendance.objects.filter(date=today).select_related('student').order_by('-timestamp')[:8]
    pending_approvals_count = ApprovalRequest.objects.filter(status=ApprovalRequest.STATUS_PENDING).count()
    df_report = load_evaluation_report(get_model_dir())

    return render(
        request,
        'attendance/dashboard.html',
        {
            'today': today,
            'total_students': total_students,
            'present_count': present_count,
            'absent_count': absent_count,
            'cutoff_time': settings_obj.cutoff_time,
            'cutoff_time_str': settings_obj.cutoff_time.strftime('%I:%M %p'),
            'recent_logs': recent_logs,
            'pending_approvals_count': pending_approvals_count,
            'df_model_name': df_report['model_name'] if df_report else f'DeepFace • {DEEPFACE_MODEL_NAME} CNN',
            'df_total_layers': df_report['total_layers'] if df_report else None,
            'df_total_params': df_report['total_parameters'] if df_report else None,
            'df_accuracy': df_report['confusion_matrix']['accuracy'] if df_report else None,
            'df_macro_f1': df_report['confusion_matrix']['macro_f1'] if df_report else None,
            'chart_data_json': json.dumps({
                'labels': chart_labels,
                'present': chart_present,
                'absent': chart_absent,
                'totals': chart_totals,
            }),
            'is_admin': is_admin_user(request.user),
        },
    )


@login_role_required
def student_list(request):
    """View all registered students."""
    students = Student.objects.all().order_by('roll_number', 'name')
    return render(
        request,
        'attendance/student_list.html',
        {
            'students': students,
            'is_admin': is_admin_user(request.user),
        },
    )


@admin_required
def student_create(request):
    """Add Student Page: Webcam-only photo capture (no file upload)."""
    if request.method == 'POST':
        if request.FILES:
            messages.error(request, 'File upload is not allowed. Please capture photo using Web Camera only.')
            return redirect('student_create')

        form = StudentWebcamForm(request.POST)
        if form.is_valid():
            data_url = form.cleaned_data['webcam_photo']
            image_bgr = decode_base64_image(data_url)
            if image_bgr is None:
                messages.error(request, 'Could not decode webcam image. Only valid image files allowed.')
            else:
                encoding, bbox = extract_face_encoding(image_bgr)
                if encoding is None:
                    messages.error(
                        request,
                        'No clear face detected in the webcam photo. Please look directly at the camera and recapture.',
                    )
                else:
                    student = form.save(commit=False)
                    if ',' in data_url:
                        data_url = data_url.split(',', 1)[1]
                    raw_bytes = base64.b64decode(data_url)
                    filename = f"{student.roll_number}_{uuid.uuid4().hex[:8]}.jpg"
                    student.photo.save(filename, ContentFile(raw_bytes), save=False)
                    student.face_encoding = encoding
                    student.save()
                    messages.success(
                        request,
                        f'Student {student.name} ({student.roll_number}) registered with DeepFace ({DEEPFACE_MODEL_NAME}) 128-D CNN embedding.',
                    )
                    return redirect('student_list')
    else:
        form = StudentWebcamForm()

    return render(request, 'attendance/student_form.html', {'form': form})


@admin_required
@require_POST
def student_delete(request, pk: int):
    """Admin-only student removal with mandatory Reason logged in DeletedStudentLog."""
    student = get_object_or_404(Student, pk=pk)
    reason = request.POST.get('reason', '').strip()
    if not reason:
        messages.error(request, 'Deletion failed: Admin must enter a Reason to remove a student.')
        return redirect(request.POST.get('next') or 'student_list')

    details = f"{student.name} ({student.roll_number}) - {student.student_class} Sec {student.section}, {student.course}"
    roll_no = student.roll_number
    with transaction.atomic():
        DeletedStudentLog.objects.create(
            student_details=details,
            roll_number=roll_no,
            reason=reason,
            deleted_by=request.user.username,
        )
        if student.photo:
            student.photo.delete(save=False)
        student.delete()

    messages.success(request, f'Removed {details}. Reason logged in Deleted Students Log.')
    return redirect(request.POST.get('next') or 'student_list')


@login_role_required
def live_scan(request):
    """Take Attendance Page: Live webcam face recognition with cutoff time rules."""
    today = timezone.localdate()
    settings_obj = SystemSettings.get_settings()
    encoded_count = Student.objects.exclude(face_encoding__isnull=True).count()
    legacy_count = sum(
        1 for s in Student.objects.exclude(face_encoding__isnull=True)
        if not s.has_face_encoding or len(s.face_encoding) != EMBEDDING_DIM
    )
    today_records = Attendance.objects.filter(date=today).select_related('student').order_by('-timestamp')[:15]
    return render(
        request,
        'attendance/live_scan.html',
        {
            'today': today,
            'cutoff_time_str': settings_obj.cutoff_time.strftime('%I:%M %p'),
            'encoded_count': encoded_count,
            'legacy_count': legacy_count,
            'deepface_model': DEEPFACE_MODEL_NAME,
            'deepface_detector': DEEPFACE_DETECTOR_BACKEND,
            'today_records': today_records,
        },
    )


@login_role_required
@require_POST
def api_scan_frame(request):
    """Process a webcam frame, match face, apply cutoff rule, and handle Already Marked / Unknown Person."""
    try:
        payload = json.loads(request.body.decode('utf-8'))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JsonResponse({'error': 'Invalid JSON payload.'}, status=400)

    image_data = payload.get('image', '')
    frame_bgr = decode_base64_image(image_data)
    if frame_bgr is None:
        return JsonResponse({'error': 'Could not decode webcam frame.'}, status=400)

    students = list(Student.objects.exclude(face_encoding__isnull=True))
    known_students = [
        (s.id, s.name, s.roll_number, s.face_encoding)
        for s in students
        if s.has_face_encoding
    ]
    student_map = {s.id: s for s in students}

    detections = detect_and_match_faces(frame_bgr, known_students)
    today = timezone.localdate()
    now_dt = timezone.localtime()
    now_time = now_dt.time()
    settings_obj = SystemSettings.get_settings()
    cutoff = settings_obj.cutoff_time
    cutoff_str = cutoff.strftime('%I:%M %p')

    enriched = []
    for det in detections:
        if det['matched'] and det['student_id'] in student_map:
            student = student_map[det['student_id']]
            existing = Attendance.objects.filter(student=student, date=today).first()
            if existing:
                det['scan_state'] = 'already_marked'
                det['status'] = existing.status
                det['message'] = 'Already Marked'
                det['photo_url'] = student.photo.url if student.photo else ''
                det['class_info'] = f"{student.student_class} - Sec {student.section}"
            else:
                if now_time <= cutoff:
                    Attendance.objects.create(
                        student=student,
                        date=today,
                        timestamp=now_dt,
                        status=Attendance.STATUS_PRESENT,
                        match_percentage=det['confidence'],
                        remarks=f'Present (Scanned at {now_dt.strftime("%I:%M %p")})',
                    )
                    det['scan_state'] = 'present_marked'
                    det['status'] = Attendance.STATUS_PRESENT
                    det['message'] = f"{student.name} - {det['confidence']}% Match - Present Marked"
                else:
                    Attendance.objects.create(
                        student=student,
                        date=today,
                        timestamp=now_dt,
                        status=Attendance.STATUS_ABSENT,
                        match_percentage=det['confidence'],
                        remarks=f'Came After {cutoff_str} (Directly Absent)',
                    )
                    ApprovalRequest.objects.create(
                        request_type=ApprovalRequest.TYPE_LATE,
                        student=student,
                        details=f"Scanned at {now_dt.strftime('%I:%M %p')} (After {cutoff_str}) - {det['confidence']}% Match",
                        status=ApprovalRequest.STATUS_PENDING,
                        date=today,
                    )
                    det['scan_state'] = 'late_absent'
                    det['status'] = Attendance.STATUS_ABSENT
                    det['message'] = f"{student.name} - {det['confidence']}% Match - Directly Absent (After {cutoff_str})"

                det['photo_url'] = student.photo.url if student.photo else ''
                det['class_info'] = f"{student.student_class} - Sec {student.section}"
        else:
            # Unknown person detected -> save photo & create Pending ApprovalRequest
            ok, buf = cv2.imencode('.jpg', frame_bgr)
            req = ApprovalRequest(
                request_type=ApprovalRequest.TYPE_UNKNOWN,
                details=f"Unknown face detected at {now_dt.strftime('%I:%M %p')}",
                status=ApprovalRequest.STATUS_PENDING,
                date=today,
            )
            if ok:
                fname = f"unknown_{now_dt.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
                req.unknown_photo.save(fname, ContentFile(buf.tobytes()), save=False)
            req.save()
            det['scan_state'] = 'unknown'
            det['status'] = 'Unknown'
            det['message'] = 'Unknown Person - Photo Saved for Admin Approval'
            det['photo_url'] = req.unknown_photo.url if req.unknown_photo else ''
            det['class_info'] = 'Unregistered'

        enriched.append(det)

    return JsonResponse({
        'date': today.isoformat(),
        'cutoff_time': cutoff_str,
        'detections': enriched,
        'frame_width': int(frame_bgr.shape[1]),
        'frame_height': int(frame_bgr.shape[0]),
    })


def _get_filter_params(request) -> tuple[date, str, str]:
    target_date = _parse_date(request.GET.get('date'))
    class_filter = request.GET.get('class_filter', 'All').strip()
    search_query = request.GET.get('q', '').strip()
    return target_date, class_filter, search_query


def _get_available_classes() -> list[str]:
    return sorted(
        set(Student.objects.values_list('student_class', flat=True))
        | set(Student.objects.values_list('section', flat=True))
    )


def _build_present_rows(target_date: date, class_filter: str = '', search_query: str = '') -> list[dict]:
    """Return only Present student rows for the given date and filters."""
    return [
        r for r in _build_report_rows(target_date, class_filter, search_query)
        if r['status'] == Attendance.STATUS_PRESENT
    ]


def _render_rows_xlsx(rows: list[dict], target_date: date, sheet_prefix: str = 'Report') -> bytes:
    headers = ['Name', 'Roll No', 'Class / Section', 'Status', 'Scan Time', 'Attendance %', 'Remarks']
    excel_rows = [
        [
            r['name'],
            r['roll_number'],
            f"{r['student_class']} - {r['section']}",
            r['status'],
            r['scan_time'],
            f"{r['attendance_pct']}%",
            r['remarks'],
        ]
        for r in rows
    ]
    return build_attendance_xlsx(headers, excel_rows, sheet_title=f"{sheet_prefix} {target_date.isoformat()}")


def _render_rows_pdf(
    rows: list[dict],
    target_date: date,
    class_filter: str,
    title: str = 'Face Recognition Attendance Report',
) -> bytes:
    headers = ['Name', 'Roll No', 'Class', 'Status', 'Time', 'Attendance %']
    pdf_rows = [
        {
            'cells': [
                r['name'],
                r['roll_number'],
                f"{r['student_class']} ({r['section']})",
                r['status'],
                r['scan_time'],
                f"{r['attendance_pct']}%",
            ],
            'is_low': r['is_low'],
        }
        for r in rows
    ]
    return build_attendance_pdf(
        title=title,
        subtitle=f"Date: {target_date.isoformat()}  |  Filter: {class_filter}  |  Red = Below 75%",
        headers=headers,
        rows=pdf_rows,
    )


@login_role_required
def attendance_report(request):
    """Attendance Report Page: Date filter, Class filter, Search, <75% Red, Excel & PDF download."""
    target_date, class_filter, search_query = _get_filter_params(request)
    rows = _build_report_rows(target_date, class_filter, search_query)

    return render(
        request,
        'attendance/report.html',
        {
            'target_date': target_date.isoformat(),
            'class_filter': class_filter,
            'search_query': search_query,
            'available_classes': _get_available_classes(),
            'rows': rows,
        },
    )


@login_role_required
def export_report_excel(request):
    """Download filtered attendance report as an Excel (.xlsx) file."""
    target_date, class_filter, search_query = _get_filter_params(request)
    rows = _build_report_rows(target_date, class_filter, search_query)
    xlsx_bytes = _render_rows_xlsx(rows, target_date, sheet_prefix='Report')
    response = HttpResponse(
        xlsx_bytes,
        content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    )
    response['Content-Disposition'] = f'attachment; filename="attendance_report_{target_date.isoformat()}.xlsx"'
    return response


@login_role_required
def export_report_pdf(request):
    """Download filtered attendance report as a PDF (.pdf) file with <75% highlighted in red."""
    target_date, class_filter, search_query = _get_filter_params(request)
    rows = _build_report_rows(target_date, class_filter, search_query)
    pdf_bytes = _render_rows_pdf(rows, target_date, class_filter)
    response = HttpResponse(pdf_bytes, content_type='application/pdf')
    response['Content-Disposition'] = f'attachment; filename="attendance_report_{target_date.isoformat()}.pdf"'
    return response


@login_role_required
def export_report_zip(request):
    """One-click download of both Excel (.xlsx) and PDF (.pdf) attendance reports in a single ZIP."""
    target_date, class_filter, search_query = _get_filter_params(request)
    rows = _build_report_rows(target_date, class_filter, search_query)
    date_str = target_date.isoformat()
    xlsx_bytes = _render_rows_xlsx(rows, target_date, sheet_prefix='Report')
    pdf_bytes = _render_rows_pdf(rows, target_date, class_filter)
    zip_bytes = build_attendance_zip([
        (f'attendance_report_{date_str}.xlsx', xlsx_bytes),
        (f'attendance_report_{date_str}.pdf', pdf_bytes),
    ])
    response = HttpResponse(zip_bytes, content_type='application/zip')
    response['Content-Disposition'] = f'attachment; filename="attendance_report_{date_str}.zip"'
    return response


@login_role_required
def present_students(request):
    """Present List Page: List of students who are present, with one-click Excel + PDF ZIP export."""
    target_date, class_filter, search_query = _get_filter_params(request)
    rows = _build_present_rows(target_date, class_filter, search_query)

    return render(
        request,
        'attendance/present_list.html',
        {
            'target_date': target_date.isoformat(),
            'class_filter': class_filter,
            'search_query': search_query,
            'available_classes': _get_available_classes(),
            'rows': rows,
        },
    )


@login_role_required
def export_present_excel(request):
    """Download filtered present students list as an Excel (.xlsx) file."""
    target_date, class_filter, search_query = _get_filter_params(request)
    rows = _build_present_rows(target_date, class_filter, search_query)
    xlsx_bytes = _render_rows_xlsx(rows, target_date, sheet_prefix='Present')
    response = HttpResponse(
        xlsx_bytes,
        content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    )
    response['Content-Disposition'] = f'attachment; filename="present_list_{target_date.isoformat()}.xlsx"'
    return response


@login_role_required
def export_present_pdf(request):
    """Download filtered present students list as a PDF (.pdf) file."""
    target_date, class_filter, search_query = _get_filter_params(request)
    rows = _build_present_rows(target_date, class_filter, search_query)
    pdf_bytes = _render_rows_pdf(
        rows,
        target_date,
        class_filter,
        title='Present Students List',
    )
    response = HttpResponse(pdf_bytes, content_type='application/pdf')
    response['Content-Disposition'] = f'attachment; filename="present_list_{target_date.isoformat()}.pdf"'
    return response


@login_role_required
def export_present_zip(request):
    """One-click download of Present List as both Excel (.xlsx) and PDF (.pdf) in a single ZIP file."""
    target_date, class_filter, search_query = _get_filter_params(request)
    rows = _build_present_rows(target_date, class_filter, search_query)
    date_str = target_date.isoformat()
    xlsx_bytes = _render_rows_xlsx(rows, target_date, sheet_prefix='Present')
    pdf_bytes = _render_rows_pdf(
        rows,
        target_date,
        class_filter,
        title='Present Students List',
    )
    zip_bytes = build_attendance_zip([
        (f'present_list_{date_str}.xlsx', xlsx_bytes),
        (f'present_list_{date_str}.pdf', pdf_bytes),
    ])
    response = HttpResponse(zip_bytes, content_type='application/zip')
    response['Content-Disposition'] = f'attachment; filename="present_list_{date_str}.zip"'
    return response


@login_role_required
def absent_students(request):
    """Absent Student Page: List of absent students today (including late after 10:00 AM) + Send SMS button."""
    today = timezone.localdate()
    settings_obj = SystemSettings.get_settings()
    cutoff_str = settings_obj.cutoff_time.strftime('%I:%M %p')

    all_students = list(Student.objects.all().order_by('roll_number', 'name'))
    records_today = {
        rec.student_id: rec
        for rec in Attendance.objects.filter(date=today).select_related('student')
    }

    absent_list = []
    for s in all_students:
        rec = records_today.get(s.id)
        if rec is None:
            absent_list.append({
                'student': s,
                'reason': 'Not Present',
                'is_late': False,
                'time': '—',
            })
        elif rec.status == Attendance.STATUS_ABSENT:
            absent_list.append({
                'student': s,
                'reason': rec.remarks or f'Came After {cutoff_str}',
                'is_late': True,
                'time': timezone.localtime(rec.timestamp).strftime('%I:%M %p'),
            })

    sms_requests = ApprovalRequest.objects.filter(
        request_type=ApprovalRequest.TYPE_SMS,
        date=today,
    ).select_related('student')[:15]

    return render(
        request,
        'attendance/absent_list.html',
        {
            'today': today,
            'cutoff_time_str': cutoff_str,
            'absent_list': absent_list,
            'sms_requests': sms_requests,
        },
    )


@login_role_required
@require_POST
def request_absent_sms(request):
    """Create a Pending SMS Sending ApprovalRequest for Admin approval."""
    today = timezone.localdate()
    student_id = request.POST.get('student_id')

    if student_id:
        student = get_object_or_404(Student, pk=student_id)
        ApprovalRequest.objects.create(
            request_type=ApprovalRequest.TYPE_SMS,
            student=student,
            details=f"SMS alert requested for absent student {student.name} ({student.roll_number}) by {request.user.username}",
            status=ApprovalRequest.STATUS_PENDING,
            date=today,
        )
        messages.success(request, f'SMS request for {student.name} submitted for Admin Approval.')
    else:
        absent_count = Student.objects.exclude(
            id__in=Attendance.objects.filter(date=today, status=Attendance.STATUS_PRESENT).values_list('student_id', flat=True)
        ).count()
        ApprovalRequest.objects.create(
            request_type=ApprovalRequest.TYPE_SMS,
            details=f"Bulk SMS alert requested for {absent_count} absent students by {request.user.username}",
            status=ApprovalRequest.STATUS_PENDING,
            date=today,
        )
        messages.success(request, f'Bulk SMS request ({absent_count} absent students) submitted for Admin Approval.')

    return redirect('absent_students')


@admin_required
def admin_approvals(request):
    """Admin Approval & Student Management Page (Admin Only)."""
    status_filter = request.GET.get('status', 'All')
    approvals_qs = ApprovalRequest.objects.select_related('student').all()
    if status_filter in (ApprovalRequest.STATUS_PENDING, ApprovalRequest.STATUS_ACCEPT, ApprovalRequest.STATUS_REJECTED):
        approvals_qs = approvals_qs.filter(status=status_filter)

    settings_obj = SystemSettings.get_settings()
    settings_form = SystemSettingsForm(instance=settings_obj)
    teacher_form = TeacherCreateForm()
    teachers = Teacher.objects.select_related('user').all()
    students = Student.objects.all().order_by('roll_number', 'name')
    deleted_logs = DeletedStudentLog.objects.all()[:20]

    return render(
        request,
        'attendance/admin_approvals.html',
        {
            'approvals': approvals_qs[:50],
            'status_filter': status_filter,
            'settings_obj': settings_obj,
            'settings_form': settings_form,
            'teacher_form': teacher_form,
            'teachers': teachers,
            'students': students,
            'deleted_logs': deleted_logs,
        },
    )


@admin_required
@require_POST
def approval_action(request, pk: int):
    """Accept or Reject an ApprovalRequest (Rejected requires a mandatory Reason)."""
    req = get_object_or_404(ApprovalRequest, pk=pk)
    decision = request.POST.get('decision', '').strip()
    reason = request.POST.get('reason', '').strip()

    if decision not in (ApprovalRequest.STATUS_ACCEPT, ApprovalRequest.STATUS_REJECTED):
        messages.error(request, 'Invalid approval action.')
        return redirect('admin_approvals')

    if decision == ApprovalRequest.STATUS_REJECTED and not reason:
        messages.error(request, 'Reason is required when rejecting an approval request.')
        return redirect('admin_approvals')

    req.status = decision
    req.reason = reason or ('Approved by Admin' if decision == ApprovalRequest.STATUS_ACCEPT else '')
    req.admin_name = request.user.username
    req.reviewed_at = timezone.now()
    req.save()

    # If Admin accepts a Late Entry request, update that student's attendance for that date to Present
    if decision == ApprovalRequest.STATUS_ACCEPT and req.request_type == ApprovalRequest.TYPE_LATE and req.student:
        Attendance.objects.filter(student=req.student, date=req.date).update(
            status=Attendance.STATUS_PRESENT,
            remarks=f'Late Entry Approved by {request.user.username}',
        )

    messages.success(request, f'{req.request_type} marked as {decision}.')
    return redirect('admin_approvals')


@admin_required
@require_POST
def update_cutoff_time(request):
    """Update Admin Set Time (e.g., 10:00 AM)."""
    settings_obj = SystemSettings.get_settings()
    form = SystemSettingsForm(request.POST, instance=settings_obj)
    if form.is_valid():
        obj = form.save(commit=False)
        obj.updated_by = request.user.username
        obj.save()
        messages.success(request, f"Admin Set Time updated to {obj.cutoff_time.strftime('%I:%M %p')}.")
    else:
        messages.error(request, 'Invalid time format.')
    return redirect(request.POST.get('next') or 'admin_approvals')


@admin_required
@require_POST
def teacher_create(request):
    """Create a Teacher record in the separate Teacher table + login user."""
    form = TeacherCreateForm(request.POST)
    if form.is_valid():
        with transaction.atomic():
            user = User.objects.create_user(
                username=form.cleaned_data['username'],
                password=form.cleaned_data['password'],
                is_staff=False,
                is_superuser=False,
            )
            Teacher.objects.create(
                user=user,
                teacher_id=form.cleaned_data['teacher_id'].strip().upper(),
                name=form.cleaned_data['name'].strip(),
                subject=form.cleaned_data['subject'].strip(),
                class_maintained=form.cleaned_data['class_maintained'].strip(),
                phone=form.cleaned_data['phone'].strip(),
            )
        messages.success(request, f"Teacher {form.cleaned_data['name']} added with separate login.")
    else:
        for field, errs in form.errors.items():
            messages.error(request, f"{field}: {', '.join(errs)}")
    return redirect('admin_approvals')


def _build_deepface_context(user, include_layers: bool = False) -> dict:
    """Build context for DeepFace CNN layers & scikit-learn confusion matrix page."""
    report = load_evaluation_report(get_model_dir())
    cnn_summary = None
    if include_layers:
        try:
            cnn_summary = get_deepface_cnn_summary(DEEPFACE_MODEL_NAME)
        except Exception:
            cnn_summary = None

    legacy_students_count = sum(
        1 for s in Student.objects.exclude(face_encoding__isnull=True)
        if not s.has_face_encoding or len(s.face_encoding) != EMBEDDING_DIM
    )
    return {
        'model_name': (report or {}).get('model_name') or f'DeepFace • {DEEPFACE_MODEL_NAME} CNN',
        'backbone': DEEPFACE_MODEL_NAME,
        'detector_backend': (report or {}).get('detector_backend') or DEEPFACE_DETECTOR_BACKEND,
        'architecture_family': (report or {}).get('architecture_family') or 'Inception-ResNet v1 (Pre-trained Deep CNN)',
        'input_shape': (report or {}).get('input_shape') or '(160, 160)',
        'embedding_dim': (report or {}).get('embedding_dim') or EMBEDDING_DIM,
        'threshold': (report or {}).get('similarity_threshold') or SIMILARITY_THRESHOLD,
        'total_layers': (cnn_summary or report or {}).get('total_layers'),
        'total_parameters': (cnn_summary or report or {}).get('total_parameters'),
        'trainable_parameters': (cnn_summary or report or {}).get('trainable_parameters'),
        'non_trainable_parameters': (cnn_summary or report or {}).get('non_trainable_parameters'),
        'layer_type_breakdown': (cnn_summary or report or {}).get('layer_type_breakdown') or [],
        'layers': (cnn_summary or {}).get('layers') or [],
        'report': report,
        'total_students': Student.objects.count(),
        'legacy_students_count': legacy_students_count,
        'is_admin': is_admin_user(user),
    }


@login_role_required
def deepface_metrics(request):
    """DeepFace CNN Architecture, Layers & scikit-learn Confusion Matrix page."""
    ctx = _build_deepface_context(request.user, include_layers=True)
    return render(request, 'attendance/deepface_metrics.html', ctx)


@admin_required
@require_POST
def evaluate_deepface_view(request):
    """Re-encode students with DeepFace CNN and recompute confusion matrices."""
    try:
        threshold = float(request.POST.get('threshold', SIMILARITY_THRESHOLD))
    except ValueError:
        threshold = SIMILARITY_THRESHOLD
    threshold = max(0.1, min(threshold, 0.99))

    detector = request.POST.get('detector', DEEPFACE_DETECTOR_BACKEND).strip().lower()
    if detector not in ('opencv', 'ssd', 'mtcnn', 'retinaface'):
        detector = DEEPFACE_DETECTOR_BACKEND

    try:
        aug_per_student = int(request.POST.get('aug_per_student', 6))
    except ValueError:
        aug_per_student = 6
    aug_per_student = max(1, min(aug_per_student, 20))

    include_unknown = request.POST.get('include_unknown') == 'on'

    try:
        report = run_deepface_evaluation_from_db(
            threshold=threshold,
            detector_backend=detector,
            val_aug_per_student=aug_per_student,
            include_unknown_captures=include_unknown,
        )
        cm = report['confusion_matrix']
        messages.success(
            request,
            f"DeepFace ({report['backbone']}, {report['total_layers']} CNN layers) evaluated! "
            f"Closed-set Accuracy: {cm['accuracy']}% | Macro F1: {cm['macro_f1']}%. "
            f"Updated {report['updated_embeddings_count']} student 128-D embeddings.",
        )
        if report.get('skipped_students'):
            messages.warning(
                request,
                f"Skipped {len(report['skipped_students'])} student(s) without detectable faces.",
            )
    except ValueError as exc:
        messages.error(request, str(exc))
    except Exception as exc:
        messages.error(request, f'DeepFace evaluation failed: {exc}')

    return redirect('deepface_metrics')


@login_role_required
def api_deepface_metrics(request):
    """Return DeepFace CNN architecture, layer summary, and confusion matrices as JSON."""
    include_layers = request.GET.get('layers', '1') != '0'
    ctx = _build_deepface_context(request.user, include_layers=include_layers)
    return JsonResponse({
        'model_name': ctx['model_name'],
        'backbone': ctx['backbone'],
        'detector_backend': ctx['detector_backend'],
        'architecture_family': ctx['architecture_family'],
        'embedding_dim': ctx['embedding_dim'],
        'similarity_threshold': ctx['threshold'],
        'total_layers': ctx['total_layers'],
        'total_parameters': ctx['total_parameters'],
        'trainable_parameters': ctx['trainable_parameters'],
        'non_trainable_parameters': ctx['non_trainable_parameters'],
        'layer_type_breakdown': ctx['layer_type_breakdown'],
        'layers': ctx['layers'][:150] if include_layers else [],
        'total_layers_returned': len(ctx['layers'][:150]) if include_layers else 0,
        'evaluation': ctx['report'],
    })
