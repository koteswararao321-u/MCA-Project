from django.urls import path

from . import views

urlpatterns = [
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),
    path('', views.dashboard, name='dashboard'),
    path('students/', views.student_list, name='student_list'),
    path('students/add/', views.student_create, name='student_create'),
    path('students/<int:pk>/delete/', views.student_delete, name='student_delete'),
    path('scan/', views.live_scan, name='live_scan'),
    path('api/scan-frame/', views.api_scan_frame, name='api_scan_frame'),
    path('reports/', views.attendance_report, name='attendance_report'),
    path('reports/export/excel/', views.export_report_excel, name='export_report_excel'),
    path('reports/export/pdf/', views.export_report_pdf, name='export_report_pdf'),
    path('reports/export/zip/', views.export_report_zip, name='export_report_zip'),
    path('present/', views.present_students, name='present_students'),
    path('present/export/excel/', views.export_present_excel, name='export_present_excel'),
    path('present/export/pdf/', views.export_present_pdf, name='export_present_pdf'),
    path('present/export/zip/', views.export_present_zip, name='export_present_zip'),
    path('absent/', views.absent_students, name='absent_students'),
    path('absent/send-sms/', views.request_absent_sms, name='request_absent_sms'),
    path('approvals/', views.admin_approvals, name='admin_approvals'),
    path('approvals/<int:pk>/action/', views.approval_action, name='approval_action'),
    path('settings/cutoff/', views.update_cutoff_time, name='update_cutoff_time'),
    path('teachers/add/', views.teacher_create, name='teacher_create'),
    path('deepface/', views.deepface_metrics, name='deepface_metrics'),
    path('deepface/evaluate/', views.evaluate_deepface_view, name='evaluate_deepface'),
    path('api/deepface-metrics/', views.api_deepface_metrics, name='api_deepface_metrics'),
]
