import base64
import io

from django import forms
from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from PIL import Image

from .models import Student, SystemSettings

User = get_user_model()


class StudentWebcamForm(forms.ModelForm):
    """Register a student using a live webcam-captured image only (no file upload)."""

    webcam_photo = forms.CharField(
        widget=forms.HiddenInput(),
        required=True,
        error_messages={'required': 'Please capture a live photo using the Web Camera.'},
    )

    class Meta:
        model = Student
        fields = ['name', 'roll_number', 'student_class', 'section', 'course', 'gender', 'email']
        widgets = {
            'name': forms.TextInput(attrs={'class': 'form-input', 'placeholder': 'e.g. Koti'}),
            'roll_number': forms.TextInput(attrs={'class': 'form-input', 'placeholder': 'e.g. 21CS042'}),
            'student_class': forms.TextInput(attrs={'class': 'form-input', 'placeholder': 'e.g. MCA-II'}),
            'section': forms.Select(attrs={'class': 'form-input'}),
            'course': forms.TextInput(attrs={'class': 'form-input', 'placeholder': 'e.g. MCA'}),
            'gender': forms.Select(attrs={'class': 'form-input'}),
            'email': forms.EmailInput(attrs={'class': 'form-input', 'placeholder': 'optional@college.edu'}),
        }

    def clean_roll_number(self):
        return self.cleaned_data['roll_number'].strip().upper()

    def clean_webcam_photo(self):
        data_url = self.cleaned_data.get('webcam_photo', '').strip()
        if not data_url:
            raise ValidationError('Only live Web Camera photo is allowed. Please capture a photo.')

        if ',' in data_url:
            header, b64_data = data_url.split(',', 1)
            if 'image/' not in header.lower():
                raise ValidationError('Only image files are allowed.')
        else:
            b64_data = data_url

        try:
            raw = base64.b64decode(b64_data, validate=True)
            img = Image.open(io.BytesIO(raw))
            img.verify()
            if img.format not in ('JPEG', 'PNG', 'WEBP'):
                raise ValidationError('Only JPEG, PNG, or WEBP image formats are allowed.')
        except ValidationError:
            raise
        except Exception:
            raise ValidationError('Invalid webcam image data. Only image files are allowed.')

        return data_url


class TeacherCreateForm(forms.Form):
    """Create a separate Teacher record and login account."""

    teacher_id = forms.CharField(
        max_length=50,
        widget=forms.TextInput(attrs={'class': 'form-input', 'placeholder': 'e.g. TCH-001'}),
    )
    name = forms.CharField(
        max_length=150,
        widget=forms.TextInput(attrs={'class': 'form-input', 'placeholder': 'e.g. Prof. Anitha'}),
    )
    subject = forms.CharField(
        max_length=120,
        widget=forms.TextInput(attrs={'class': 'form-input', 'placeholder': 'e.g. Machine Learning'}),
    )
    class_maintained = forms.CharField(
        max_length=80,
        widget=forms.TextInput(attrs={'class': 'form-input', 'placeholder': 'e.g. MCA - Section A'}),
    )
    phone = forms.CharField(
        max_length=20,
        widget=forms.TextInput(attrs={'class': 'form-input', 'placeholder': 'e.g. 9876543210'}),
    )
    username = forms.CharField(
        max_length=150,
        widget=forms.TextInput(attrs={'class': 'form-input', 'placeholder': 'Teacher login username'}),
    )
    password = forms.CharField(
        widget=forms.PasswordInput(attrs={'class': 'form-input', 'placeholder': 'Teacher login password'}),
    )

    def clean_username(self):
        username = self.cleaned_data['username'].strip()
        if User.objects.filter(username=username).exists():
            raise ValidationError('This username is already taken.')
        return username


class SystemSettingsForm(forms.ModelForm):
    """Admin form to set the classroom entry cutoff time (default 10:00 AM)."""

    class Meta:
        model = SystemSettings
        fields = ['cutoff_time']
        widgets = {
            'cutoff_time': forms.TimeInput(
                attrs={'class': 'form-input', 'type': 'time'},
                format='%H:%M',
            )
        }
