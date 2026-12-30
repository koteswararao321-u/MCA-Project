from functools import wraps
from urllib.parse import quote

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import redirect


def is_admin_user(user) -> bool:
    """Return True only for active authenticated staff/superuser admins."""
    return bool(user and user.is_authenticated and user.is_active and (user.is_staff or user.is_superuser))


def is_teacher_user(user) -> bool:
    """Return True for active authenticated users with a Teacher profile."""
    if not (user and user.is_authenticated and user.is_active):
        return False
    return hasattr(user, 'teacher_profile')


def is_authorized_user(user) -> bool:
    """Return True for either Admin or Teacher accounts."""
    return is_admin_user(user) or is_teacher_user(user)


def admin_required(view_func):
    """Restrict a view strictly to logged-in administrators."""

    @wraps(view_func)
    def _wrapped(request, *args, **kwargs):
        is_api = request.path.startswith('/api/') or 'application/json' in request.headers.get('Accept', '')
        if not request.user.is_authenticated:
            if is_api:
                return JsonResponse({'error': 'Authentication required.'}, status=401)
            next_url = quote(request.get_full_path(), safe='/?=&')
            return redirect(f"{settings.LOGIN_URL}?next={next_url}")

        if not is_admin_user(request.user):
            if is_api:
                return JsonResponse({'error': 'Administrator privileges required.'}, status=403)
            return redirect(f"{settings.LOGIN_URL}?error=admin_only")

        return view_func(request, *args, **kwargs)

    return _wrapped


def login_role_required(view_func):
    """Allow both Admin and Teacher accounts, redirecting others to login."""

    @wraps(view_func)
    def _wrapped(request, *args, **kwargs):
        is_api = request.path.startswith('/api/') or 'application/json' in request.headers.get('Accept', '')
        if not request.user.is_authenticated:
            if is_api:
                return JsonResponse({'error': 'Authentication required.'}, status=401)
            next_url = quote(request.get_full_path(), safe='/?=&')
            return redirect(f"{settings.LOGIN_URL}?next={next_url}")

        if not is_authorized_user(request.user):
            if is_api:
                return JsonResponse({'error': 'Admin or Teacher login required.'}, status=403)
            return redirect(f"{settings.LOGIN_URL}?error=role_required")

        return view_func(request, *args, **kwargs)

    return _wrapped
