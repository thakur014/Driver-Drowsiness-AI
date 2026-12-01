from django.conf import settings
from django.shortcuts import redirect
from django.urls import reverse

from .user_db import set_user_id


class LoginRequiredMiddleware:
    """Every page needs login except landing, login, signup, admin and static."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        set_user_id(request.user.id if request.user.is_authenticated else None)
        open_paths = {reverse("landing"), reverse("login"),
                      reverse("signup"), reverse("logout")}
        static_prefix = "/" + settings.STATIC_URL.lstrip("/")

        if (
            not request.user.is_authenticated
            and request.path not in open_paths
            and not request.path.startswith(("/admin/", static_prefix))
        ):
            return redirect(f"{reverse('login')}?next={request.path}")

        return self.get_response(request)
