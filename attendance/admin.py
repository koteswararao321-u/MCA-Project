from django.contrib import admin

from .models import (
    ApprovalRequest,
    Attendance,
    DeletedStudentLog,
    Student,
    SystemSettings,
    Teacher,
)


@admin.register(Student)
class StudentAdmin(admin.ModelAdmin):
    list_display = ('roll_number', 'name', 'student_class', 'section', 'course', 'gender', 'has_face_encoding', 'created_at')
    list_filter = ('student_class', 'section', 'course', 'gender')
    search_fields = ('name', 'roll_number', 'course')
    readonly_fields = ('created_at',)


@admin.register(Teacher)
class TeacherAdmin(admin.ModelAdmin):
    list_display = ('teacher_id', 'name', 'subject', 'class_maintained', 'phone', 'user')
    search_fields = ('teacher_id', 'name', 'subject', 'class_maintained')


@admin.register(Attendance)
class AttendanceAdmin(admin.ModelAdmin):
    list_display = ('student', 'date', 'status', 'match_percentage', 'timestamp', 'remarks')
    list_filter = ('date', 'status')
    search_fields = ('student__name', 'student__roll_number')


@admin.register(SystemSettings)
class SystemSettingsAdmin(admin.ModelAdmin):
    list_display = ('cutoff_time', 'updated_by', 'updated_at')


@admin.register(ApprovalRequest)
class ApprovalRequestAdmin(admin.ModelAdmin):
    list_display = ('request_type', 'student', 'status', 'reason', 'admin_name', 'date', 'created_at')
    list_filter = ('request_type', 'status', 'date')
    search_fields = ('student__name', 'student__roll_number', 'details', 'reason')


@admin.register(DeletedStudentLog)
class DeletedStudentLogAdmin(admin.ModelAdmin):
    list_display = ('student_details', 'roll_number', 'reason', 'deleted_by', 'date')
    search_fields = ('student_details', 'roll_number', 'reason', 'deleted_by')
