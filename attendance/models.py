from datetime import time

from django.conf import settings
from django.db import models
from django.utils import timezone


class Student(models.Model):
    """Registered student with webcam-captured photo and JSON face encoding."""

    SECTION_CHOICES = [
        ('A', 'Section A'),
        ('B', 'Section B'),
        ('C', 'Section C'),
    ]
    GENDER_CHOICES = [
        ('Male', 'Male'),
        ('Female', 'Female'),
        ('Other', 'Other'),
    ]

    name = models.CharField(max_length=150)
    roll_number = models.CharField(max_length=50, unique=True)
    student_class = models.CharField(max_length=50, default='MCA')
    section = models.CharField(max_length=10, choices=SECTION_CHOICES, default='A')
    course = models.CharField(max_length=100, default='MCA')
    gender = models.CharField(max_length=15, choices=GENDER_CHOICES, default='Male')
    email = models.EmailField(blank=True, default='')
    photo = models.ImageField(upload_to='student_photos/')
    face_encoding = models.JSONField(blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['roll_number', 'name']

    def __str__(self):
        return f"{self.name} ({self.roll_number})"

    @property
    def has_face_encoding(self) -> bool:
        return isinstance(self.face_encoding, list) and len(self.face_encoding) > 0


class Teacher(models.Model):
    """Separate Teacher table linked to Django User for Teacher Login."""

    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name='teacher_profile',
    )
    teacher_id = models.CharField(max_length=50, unique=True)
    name = models.CharField(max_length=150)
    subject = models.CharField(max_length=120)
    class_maintained = models.CharField(max_length=80)
    phone = models.CharField(max_length=20)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['teacher_id', 'name']

    def __str__(self):
        return f"{self.name} ({self.teacher_id}) - {self.class_maintained}"


class Attendance(models.Model):
    """Daily attendance record for a student."""

    STATUS_PRESENT = 'Present'
    STATUS_ABSENT = 'Absent'
    STATUS_CHOICES = [
        (STATUS_PRESENT, 'Present'),
        (STATUS_ABSENT, 'Absent'),
    ]

    student = models.ForeignKey(
        Student,
        on_delete=models.CASCADE,
        related_name='attendance_records',
    )
    date = models.DateField(default=timezone.localdate)
    timestamp = models.DateTimeField(default=timezone.now)
    status = models.CharField(
        max_length=10,
        choices=STATUS_CHOICES,
        default=STATUS_PRESENT,
    )
    match_percentage = models.FloatField(default=0.0)
    remarks = models.CharField(max_length=200, blank=True, default='')

    class Meta:
        unique_together = ('student', 'date')
        ordering = ['-date', '-timestamp']

    def __str__(self):
        return f"{self.student.name} - {self.date} ({self.status})"


class SystemSettings(models.Model):
    """System-wide settings controlled by Admin (e.g., classroom entry cutoff time)."""

    cutoff_time = models.TimeField(default=time(10, 0))
    updated_by = models.CharField(max_length=150, blank=True, default='admin')
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name_plural = 'System Settings'

    def __str__(self):
        return f"Admin Set Time: {self.cutoff_time.strftime('%I:%M %p')}"

    @classmethod
    def get_settings(cls):
        obj, _ = cls.objects.get_or_create(pk=1, defaults={'cutoff_time': time(10, 0)})
        return obj


class ApprovalRequest(models.Model):
    """Admin Approval workflow for SMS Sending, Late Entry, and Unknown Person."""

    TYPE_SMS = 'SMS Sending'
    TYPE_LATE = 'Late Entry'
    TYPE_UNKNOWN = 'Unknown Person'
    TYPE_CHOICES = [
        (TYPE_SMS, 'SMS Sending'),
        (TYPE_LATE, 'Late Entry'),
        (TYPE_UNKNOWN, 'Unknown Person'),
    ]

    STATUS_PENDING = 'Pending'
    STATUS_ACCEPT = 'Accept'
    STATUS_REJECTED = 'Rejected'
    STATUS_CHOICES = [
        (STATUS_PENDING, 'Pending'),
        (STATUS_ACCEPT, 'Accept'),
        (STATUS_REJECTED, 'Rejected'),
    ]

    request_type = models.CharField(max_length=30, choices=TYPE_CHOICES)
    student = models.ForeignKey(
        Student,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='approval_requests',
    )
    unknown_photo = models.ImageField(upload_to='unknown_faces/', blank=True, null=True)
    details = models.CharField(max_length=255, blank=True, default='')
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default=STATUS_PENDING)
    reason = models.TextField(blank=True, default='')
    admin_name = models.CharField(max_length=150, blank=True, default='')
    date = models.DateField(default=timezone.localdate)
    created_at = models.DateTimeField(auto_now_add=True)
    reviewed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.request_type} - {self.status} ({self.date})"


class DeletedStudentLog(models.Model):
    """Audit log when Admin removes a student from the database with mandatory reason."""

    student_details = models.CharField(max_length=255)
    roll_number = models.CharField(max_length=50, blank=True, default='')
    reason = models.TextField()
    deleted_by = models.CharField(max_length=150)
    date = models.DateTimeField(default=timezone.now)

    class Meta:
        ordering = ['-date']

    def __str__(self):
        return f"Deleted: {self.student_details} by {self.deleted_by}"
