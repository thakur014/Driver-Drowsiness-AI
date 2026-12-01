from django.contrib.auth import views as auth_views
from django.urls import path

from . import auth_views as my_auth
from . import views
from .forms import StyledLoginForm


urlpatterns = [

    # Public pages
    path("", my_auth.landing, name="landing"),
    path("signup/", my_auth.signup, name="signup"),
    path(
        "login/",
        auth_views.LoginView.as_view(
            template_name="registration/login.html",
            authentication_form=StyledLoginForm,
            redirect_authenticated_user=True,
        ),
        name="login",
    ),
    path("logout/", auth_views.LogoutView.as_view(), name="logout"),

    # Dashboard (was "" before)
    path("dashboard/", views.home, name="home"),

    path("sessions/", views.sessions, name="sessions"),
    path("sessions/<int:session_id>/", views.session_details, name="session_details"),
    path("analytics/", views.analytics, name="analytics"),
    path("alerts/", views.alerts, name="alerts"),
    path("live/", views.live_monitor, name="live_monitor"),

    path("api/start-ai/", views.start_ai, name="start_ai"),
    path("api/stop-ai/", views.stop_ai, name="stop_ai"),
    path("api/ai-status/", views.ai_status, name="ai_status"),
    path("api/live-status/", views.live_status, name="live_status"),

    path("camera/", views.live_camera, name="live_camera"),
    path("live-frame/", views.live_frame, name="live_frame"),

    path("ai/start/", views.start_ai, name="start_ai"),
    path("ai/stop/", views.stop_ai, name="stop_ai"),
    path("ai/status/", views.ai_status, name="ai_status"),

    path("live/receive-frame/", views.receive_browser_frame, name="receive_browser_frame"),
]
