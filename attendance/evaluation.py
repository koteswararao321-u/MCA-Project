"""Confusion matrix & classification evaluation using DeepFace CNN embeddings + scikit-learn."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .face_engine import (
    DEEPFACE_DETECTOR_BACKEND,
    DEEPFACE_MODEL_NAME,
    EMBEDDING_DIM,
    SIMILARITY_THRESHOLD,
    extract_embedding_from_aligned_face,
    get_deepface_cnn_summary,
)

EVALUATION_FILENAME = 'deepface_evaluation.json'


def compute_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    labels: list[str],
) -> dict:
    """Compute multi-class confusion matrix and metrics via scikit-learn."""
    n_classes = len(labels)
    class_indices = list(range(n_classes))

    if len(y_true) == 0:
        cm_np = np.zeros((n_classes, n_classes), dtype=int)
        acc = 0.0
        p_cls = np.zeros(n_classes)
        r_cls = np.zeros(n_classes)
        f_cls = np.zeros(n_classes)
        sup_cls = np.zeros(n_classes, dtype=int)
        mp = mr = mf = wp = wr = wf = 0.0
    else:
        cm_np = confusion_matrix(y_true, y_pred, labels=class_indices)
        acc = float(accuracy_score(y_true, y_pred))
        p_cls, r_cls, f_cls, sup_cls = precision_recall_fscore_support(
            y_true, y_pred, labels=class_indices, zero_division=0
        )
        mp, mr, mf, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro', zero_division=0
        )
        wp, wr, wf, _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted', zero_division=0
        )

    matrix = cm_np.tolist()
    normalized_rows = []
    per_class = []
    for i, label in enumerate(labels):
        row_sum = int(np.sum(cm_np[i]))
        col_sum = int(np.sum(cm_np[:, i]))
        tp = int(cm_np[i, i])
        fp = col_sum - tp
        fn = row_sum - tp
        normalized_rows.append(
            [round((int(c) / row_sum) * 100.0, 1) if row_sum > 0 else 0.0 for c in cm_np[i]]
        )
        per_class.append({
            'index': i,
            'label': label,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'support': int(sup_cls[i]),
            'precision': round(float(p_cls[i]) * 100.0, 2),
            'recall': round(float(r_cls[i]) * 100.0, 2),
            'f1_score': round(float(f_cls[i]) * 100.0, 2),
        })

    total = int(np.sum(cm_np))
    correct = int(np.trace(cm_np))
    return {
        'labels': labels,
        'matrix': matrix,
        'normalized_matrix': normalized_rows,
        'total_samples': total,
        'correct_predictions': correct,
        'accuracy': round(acc * 100.0, 2),
        'macro_precision': round(float(mp) * 100.0, 2),
        'macro_recall': round(float(mr) * 100.0, 2),
        'macro_f1': round(float(mf) * 100.0, 2),
        'weighted_precision': round(float(wp) * 100.0, 2),
        'weighted_recall': round(float(wr) * 100.0, 2),
        'weighted_f1': round(float(wf) * 100.0, 2),
        'per_class': per_class,
    }


def compute_binary_confusion_matrix(
    is_known_true: list[bool],
    is_matched_pred: list[bool],
) -> dict:
    """Compute binary verification confusion matrix (Registered vs Unknown)."""
    tp = fp = fn = tn = 0
    for actual, pred in zip(is_known_true, is_matched_pred):
        if actual and pred:
            tp += 1
        elif not actual and pred:
            fp += 1
        elif actual and not pred:
            fn += 1
        else:
            tn += 1

    total = tp + fp + fn + tn
    accuracy = round(((tp + tn) / total) * 100.0, 2) if total > 0 else 0.0
    precision = round((tp / (tp + fp)) * 100.0, 2) if (tp + fp) > 0 else 0.0
    recall = round((tp / (tp + fn)) * 100.0, 2) if (tp + fn) > 0 else 0.0
    f1 = round((2 * precision * recall / (precision + recall)), 2) if (precision + recall) > 0 else 0.0
    far = round((fp / (fp + tn)) * 100.0, 2) if (fp + tn) > 0 else 0.0
    frr = round((fn / (fn + tp)) * 100.0, 2) if (fn + tp) > 0 else 0.0

    return {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn,
        'total': total,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'far': far,
        'frr': frr,
    }


def _augment_face_bgr(face_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Create realistic webcam-style variations of a cropped BGR face for evaluation."""
    h, w = face_bgr.shape[:2]
    img = face_bgr.astype(np.float32)

    if rng.random() < 0.5:
        img = cv2.flip(img, 1)

    angle = float(rng.uniform(-10.0, 10.0))
    scale = float(rng.uniform(0.92, 1.08))
    tx = float(rng.uniform(-0.04 * w, 0.04 * w))
    ty = float(rng.uniform(-0.04 * h, 0.04 * h))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    alpha = float(rng.uniform(0.80, 1.20))
    beta = float(rng.uniform(-20.0, 20.0))
    img = img * alpha + beta

    if rng.random() < 0.35:
        img = cv2.GaussianBlur(img, (3, 3), 0.7)

    noise_std = float(rng.uniform(0.0, 6.0))
    if noise_std > 0.0:
        img = img + rng.normal(0.0, noise_std, size=img.shape).astype(np.float32)

    return np.clip(img, 0, 255).astype(np.uint8)


def evaluate_deepface_samples(
    student_samples: list[dict],
    model_dir: Path | str,
    model_name: str = DEEPFACE_MODEL_NAME,
    detector_backend: str = DEEPFACE_DETECTOR_BACKEND,
    threshold: float = SIMILARITY_THRESHOLD,
    val_aug_per_student: int = 6,
    unknown_faces_bgr: Optional[list[np.ndarray]] = None,
    seed: int = 42,
) -> tuple[dict, dict[int, list[float]]]:
    """Encode students with DeepFace CNN and build sklearn confusion matrices.

    Each item in `student_samples`:
      {'student_id': int, 'name': str, 'roll_number': str, 'face_bgr': np.ndarray, 'canonical_embedding': list[float]}
    """
    if len(student_samples) < 2:
        raise ValueError('At least 2 registered students with detectable faces are required to compute a confusion matrix.')

    rng = np.random.default_rng(seed)
    labels = [f"{s['name']} ({s['roll_number']})" for s in student_samples]
    embeddings_by_id: dict[int, list[float]] = {}
    gallery_vectors = []

    for s in student_samples:
        emb = s.get('canonical_embedding')
        if not emb:
            emb = extract_embedding_from_aligned_face(s['face_bgr'], model_name=model_name)
        if emb is None:
            raise ValueError(f"Could not extract DeepFace embedding for {s['name']} ({s['roll_number']}).")
        embeddings_by_id[int(s['student_id'])] = emb
        gallery_vectors.append(np.asarray(emb, dtype=np.float32))

    gallery_matrix = np.stack(gallery_vectors, axis=0)  # (C, D), L2-normalized

    y_true_closed: list[int] = []
    y_pred_closed: list[int] = []
    y_true_open: list[int] = []
    y_pred_open: list[int] = []
    is_known_true: list[bool] = []
    is_matched_pred: list[bool] = []
    unknown_idx = len(labels)

    for class_idx, sample in enumerate(student_samples):
        for _ in range(val_aug_per_student):
            aug_bgr = _augment_face_bgr(sample['face_bgr'], rng)
            emb = extract_embedding_from_aligned_face(aug_bgr, model_name=model_name)
            if emb is None:
                continue
            sims = gallery_matrix @ np.asarray(emb, dtype=np.float32)
            best_j = int(np.argmax(sims))
            best_score = float(sims[best_j])

            y_true_closed.append(class_idx)
            y_pred_closed.append(best_j)
            y_true_open.append(class_idx)
            is_known_true.append(True)
            if best_score >= threshold:
                y_pred_open.append(best_j)
                is_matched_pred.append(True)
            else:
                y_pred_open.append(unknown_idx)
                is_matched_pred.append(False)

    unknown_count = 0
    if unknown_faces_bgr:
        for u_bgr in unknown_faces_bgr:
            emb = extract_embedding_from_aligned_face(u_bgr, model_name=model_name)
            if emb is None:
                continue
            unknown_count += 1
            sims = gallery_matrix @ np.asarray(emb, dtype=np.float32)
            best_j = int(np.argmax(sims))
            best_score = float(sims[best_j])
            y_true_open.append(unknown_idx)
            is_known_true.append(False)
            if best_score >= threshold:
                y_pred_open.append(best_j)
                is_matched_pred.append(True)
            else:
                y_pred_open.append(unknown_idx)
                is_matched_pred.append(False)

    closed_cm = compute_confusion_matrix(y_true_closed, y_pred_closed, labels)
    open_cm = compute_confusion_matrix(y_true_open, y_pred_open, [*labels, 'Unknown'])
    binary_cm = compute_binary_confusion_matrix(is_known_true, is_matched_pred)
    cnn_summary = get_deepface_cnn_summary(model_name=model_name)

    report = {
        'evaluated_at': datetime.now(timezone.utc).isoformat(),
        'model_name': cnn_summary['model_name'],
        'backbone': model_name,
        'architecture_family': cnn_summary['architecture_family'],
        'detector_backend': detector_backend,
        'input_shape': cnn_summary['input_shape'],
        'embedding_dim': cnn_summary.get('embedding_dim', EMBEDDING_DIM),
        'total_layers': cnn_summary['total_layers'],
        'total_parameters': cnn_summary['total_parameters'],
        'trainable_parameters': cnn_summary['trainable_parameters'],
        'non_trainable_parameters': cnn_summary['non_trainable_parameters'],
        'layer_type_breakdown': cnn_summary['layer_type_breakdown'],
        'similarity_threshold': threshold,
        'distance_threshold': round(1.0 - threshold, 4),
        'num_classes': len(labels),
        'val_samples': len(y_true_closed),
        'unknown_eval_samples': unknown_count,
        'evaluation_note': (
            'Student embeddings use the pre-trained DeepFace CNN. Closed-set validation metrics are '
            'measured on unseen augmented face variants; Unknown captures (if included) are unreviewed '
            'Pending snapshots unless manually labeled by Admin.'
        ),
        'confusion_matrix': closed_cm,
        'open_set_confusion_matrix': open_cm,
        'binary_confusion_matrix': binary_cm,
    }

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    eval_path = model_dir / EVALUATION_FILENAME
    eval_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report, embeddings_by_id


def load_evaluation_report(model_dir: Path | str) -> Optional[dict]:
    """Load the saved DeepFace evaluation report JSON, or None if not yet generated."""
    eval_path = Path(model_dir) / EVALUATION_FILENAME
    if not eval_path.exists():
        return None
    try:
        return json.loads(eval_path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError):
        return None
