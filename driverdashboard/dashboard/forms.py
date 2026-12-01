from django import forms
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm
from django.contrib.auth.models import User


def _style(form, placeholders):
    for name, field in form.fields.items():
        field.widget.attrs.update({
            "class": "auth-input",
            "placeholder": placeholders.get(name, ""),
        })


class StyledLoginForm(AuthenticationForm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _style(self, {"username": "Username", "password": "Password"})


class SignupForm(UserCreationForm):
    email = forms.EmailField(required=True)

    class Meta(UserCreationForm.Meta):
        model = User
        fields = ("username", "email")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _style(self, {
            "username": "Choose a username",
            "email": "you@example.com",
            "password1": "Create a password",
            "password2": "Repeat the password",
        })
