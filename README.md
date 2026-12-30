# MCA-Project

## Face Recognition Attendance System (Django MCA Project)

Secure, Accurate, Automated Attendance with Face Recognition.

## Features Implemented
1. **Login Page (`/login/`)**: Dual role login (**Admin Login** & **Teacher Login**) with cutoff time rule (`Before 10:00 AM = Present`, `After 10:00 AM = Directly Absent`).
2. **Dashboard (`/`)**: Total Students, Present Today, Absent Today, Admin Set Time (`10:00 AM`), plus Class-wise Bar Chart & Section-wise Pie Chart.
3. **Add Student (`/students/add/`)**: Webcam-only student registration (no file upload allowed), saving photo & face encoding to database.
4. **Take Attendance (`/scan/`)**: Live face scan showing Name, Roll No, Photo, Match % (`Present Marked`, `Already Marked` in red, `Directly Absent` after cutoff, and `Unknown Person` saved for Admin Approval).
5. **Attendance Report (`/reports/`)**: Date picker, Class/Section filter, Student search, Attendance % (`< 75%` highlighted in Red), and **Download Excel (.xlsx)** & **Download PDF (.pdf)** buttons.
6. **Absent Student Page (`/absent/`)**: Today's absent list (including late entries after 10:00 AM) and **Send SMS** button (requires Admin Approval).
7. **Admin Approval & Student Management (`/approvals/`)**: Pending / Accept / Rejected workflow for SMS Sending, Late Entry, and Unknown Person (mandatory Reason on Reject), plus Student Removal with mandatory Reason logged in `DeletedStudentLog`, Cutoff Time settings, and separate Teacher management.
8. **DeepFace CNN Layers & Confusion Matrix (`/deepface/` & `/api/deepface-metrics/`)**: Real **DeepFace (`Facenet`, 128-D Inception-ResNet v1 CNN)** face detection & recognition on **ONNX Runtime**, live CNN layer inspector (357 ONNX graph nodes, layer-type breakdown, shapes, 22.8M parameters), `scikit-learn` Closed-Set / Open-Set / Binary Verification (`TP`, `FP`, `FN`, `TN`, `FAR`, `FRR`) confusion matrices, per-class Precision/Recall/F1 report, and in-page JSON API modal.
9. **Central Database (`db.sqlite3` / `database_schema.sql`)**: Student, Teacher, Attendance, SystemSettings, ApprovalRequest, and DeletedStudentLog tables.

## DeepFace Evaluation CLI
```bash
python manage.py evaluate_deepface --detector opencv --threshold 0.60
```

## Quick Start
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

Set `DJANGO_SECRET_KEY` to a unique secret before deploying. Local databases,
uploaded photos, generated media, and virtual environments are excluded from Git.
