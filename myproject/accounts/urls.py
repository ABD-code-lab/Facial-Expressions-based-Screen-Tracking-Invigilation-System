from django.urls import path
from . import views
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    # ==================================================================================================
    #                                           Home Page
    # ==================================================================================================
    path('', views.home, name='home'),

    # ==================================================================================================
    #                                       Authentication System
    # ==================================================================================================

    path('register/', views.register, name='register'),
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),

    # ==================================================================================================
    #                                            Dashboards
    # ==================================================================================================

    path('admin-dashboard/', views.admin_dashboard, name='admin_dashboard'),
    path('organization-dashboard/', views.organization_dashboard, name='organization_dashboard'),
    path('candidate-dashboard/', views.candidate_dashboard, name='candidate_dashboard'),

    # ==================================================================================================
    #                                           Admin URLs
    # ==================================================================================================

    path('admin-dashboard/organizations/', views.view_organizations, name='view_organizations'),
    path('admin-dashboard/candidates/', views.view_candidates, name='view_candidates'),
    
    path('organizations/delete/<int:org_id>/', views.delete_organization, name='delete_organization'),
    path('candidates/delete/<int:candidate_id>/', views.delete_candidate, name='delete_candidate'),

    path('admin-dashboard/assign-candidate/', views.assign_candidate, name='assign_candidate'),
    path('assignments-list/', views.assignments_list, name='assignments_list'),

    # ==================================================================================================
    #                                        Organization URLs
    # ==================================================================================================

    path('org-candidates/', views.org_candidates, name='org_candidates'),
    path('admin-dashboard/new-candidates/delete/<int:candidate_id>/', views.delete_new_candidate, name='delete_new_candidate'),

    path('payment/', views.organization_payment, name='organization_payment'),
    path('admin-dashboard/payments/', views.admin_payment_list, name='admin_payment_list'),

    path('organization-dashboard/add-candidate/', views.add_candidate, name='add_candidate'),
    path('admin-dashboard/new-candidates/', views.candidate_list, name='candidate_list'),

    path('create-test/', views.create_test, name='create_test'),
    path('add-question/<int:test_id>/', views.add_question, name='add_question'),
    path('tests/', views.tests_list, name='tests_list'),
    path('start-test/<int:test_id>/', views.start_test, name='start_test'),
    path('results/', views.results_list, name='results_list'),
    path('test/<int:test_id>/questions/', views.test_questions, name='test_questions'),


    path("log-cheating/", views.log_cheating_event, name="log_cheating"),
    path("organization/alerts/", views.org_cheating_alerts, name="org_alerts"),
    path("clear-cheating-events/", views.clear_cheating_events, name="clear_events"),

    path("video-call/<str:room_name>/", views.video_call, name="video_call"),

    path("org/monitor/<int:test_id>/", views.org_monitor_test, name="org_monitor_test"),
    path('api/stop-proctoring/', views.stop_proctoring, name='stop_proctoring'),
    path('api/start-proctoring/', views.start_proctoring, name='start_proctoring'),

    path('live-tracking/', views.live_tracking, name='live-tracking'),
    path('organization/reports/', views.organization_reports, name='organization_reports'),
    path('organization/reports/download/<int:report_id>/', views.download_report, name='download_report'),

    # ==================================================================================================
    #                                         Candidate URLs
    # ==================================================================================================

    path('candidate-tests/', views.candidate_tests_list, name='candidate_tests_list'),
]  + static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)