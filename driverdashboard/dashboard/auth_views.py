from django.contrib.auth import login
from django.shortcuts import redirect, render

from .forms import SignupForm


def landing(request):
    return render(request, "dashboard/landing.html")


def signup(request):
    if request.user.is_authenticated:
        return redirect("home")

    form = SignupForm(request.POST or None)

    if request.method == "POST" and form.is_valid():
        user = form.save()
        login(request, user)
        return redirect("home")

    return render(request, "registration/signup.html", {"form": form})
