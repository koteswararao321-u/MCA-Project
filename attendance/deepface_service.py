"""Database bridge to re-encode students with DeepFace CNN and build confusion matrices."""

from __future__ import annotations

from django.db import transaction

from .evaluation import evaluate_deepface_samples
from .face_engine import (
    DEEPFACE_DETECTOR_BACKEND,
    DEEPFACE_MODEL_NAME,
    SIMILARITY_THRESHOLD,
    extract_face_crop_bgr,
    extract_face_encoding,
    get_model_dir,
    load_image_from_path,
)
from .models import ApprovalRequest, Student


def run_deepface_evaluation_from_db(
    threshold: float = SIMILARITY_THRESHOLD,
    detector_backend: str = DEEPFACE_DETECTOR_BACKEND,
    model_name: str = DEEPFACE_MODEL_NAME,
    val_aug_per_student: int = 6,
    include_unknown_captures: bool = True,
) -> dict:
    """Re-encode registered students with DeepFace CNN and generate sklearn confusion matrices."""
    students = list(Student.objects.all().order_by('id'))
    student_samples = []
    skipped_students = []

    for student in students:
        if not student.photo:
            skipped_students.append(f'{student.name} ({student.roll_number}): no photo')
            continue
        try:
            image_path = student.photo.path
        except Exception:
            skipped_students.append(f'{student.name} ({student.roll_number}): invalid photo path')
            continue

        img_bgr = load_image_from_path(image_path)
        if img_bgr is None:
            skipped_students.append(f'{student.name} ({student.roll_number}): unreadable image')
            continue

        face_crop, _ = extract_face_crop_bgr(img_bgr, detector_backend=detector_backend)
        if face_crop is None:
            skipped_students.append(f'{student.name} ({student.roll_number}): no face detected')
            continue

        emb, _ = extract_face_encoding(img_bgr, model_name=model_name, detector_backend=detector_backend)
        student_samples.append({
            'student_id': student.id,
            'name': student.name,
            'roll_number': student.roll_number,
            'face_bgr': face_crop,
            'canonical_embedding': emb,
        })

    unknown_faces = []
    if include_unknown_captures:
        unknown_reqs = ApprovalRequest.objects.filter(
            request_type=ApprovalRequest.TYPE_UNKNOWN,
        ).exclude(unknown_photo='')[:30]
        for req in unknown_reqs:
            try:
                img_bgr = load_image_from_path(req.unknown_photo.path)
            except Exception:
                continue
            if img_bgr is None:
                continue
            crop, _ = extract_face_crop_bgr(img_bgr, detector_backend=detector_backend)
            if crop is not None:
                unknown_faces.append(crop)

    report, embeddings_by_id = evaluate_deepface_samples(
        student_samples=student_samples,
        model_dir=get_model_dir(),
        model_name=model_name,
        detector_backend=detector_backend,
        threshold=threshold,
        val_aug_per_student=val_aug_per_student,
        unknown_faces_bgr=unknown_faces,
    )

    with transaction.atomic():
        for student in students:
            if student.id in embeddings_by_id:
                student.face_encoding = embeddings_by_id[student.id]
                student.save(update_fields=['face_encoding'])

    report['skipped_students'] = skipped_students
    report['updated_embeddings_count'] = len(embeddings_by_id)
    return report
