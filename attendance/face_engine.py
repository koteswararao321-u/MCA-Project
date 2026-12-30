"""DeepFace CNN face detection, embedding extraction, and matching engine.

Uses DeepFace's pre-trained FaceNet CNN backbone (128-D L2-normalized embeddings)
with OpenCV/SSD/MTCNN face detection. DeepFace & TensorFlow are imported lazily
so Django startup and unit tests remain fast.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from django.conf import settings

DEEPFACE_MODEL_NAME = 'Facenet'
DEEPFACE_DETECTOR_BACKEND = 'opencv'
EMBEDDING_DIM = 128
# DeepFace FaceNet default cosine distance threshold is 0.40 -> cosine similarity >= 0.60
SIMILARITY_THRESHOLD = 0.60
MODEL_SUBDIR = 'models'
CNN_SUMMARY_FILENAME = 'deepface_cnn_summary.json'

_FACE_CASCADE = cv2.CascadeClassifier(
    str(Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml')
)
_DEEPFACE_MOD = None
_CACHED_CNN_SUMMARY: dict[str, dict] = {}


def get_model_dir() -> Path:
    """Return directory where DeepFace evaluation metrics are stored."""
    media_root = getattr(settings, 'MEDIA_ROOT', Path(__file__).resolve().parent.parent / 'media')
    return Path(media_root) / MODEL_SUBDIR


def _get_deepface():
    """Lazily import DeepFace (and TensorFlow backend)."""
    global _DEEPFACE_MOD
    if _DEEPFACE_MOD is None:
        from deepface import DeepFace  # type: ignore

        _DEEPFACE_MOD = DeepFace
    return _DEEPFACE_MOD


def decode_base64_image(data_url: str) -> Optional[np.ndarray]:
    """Decode a base64 image string or data URL into a BGR numpy array."""
    if not data_url:
        return None
    if ',' in data_url:
        data_url = data_url.split(',', 1)[1]
    try:
        raw = base64.b64decode(data_url)
    except Exception:
        return None
    buf = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def load_image_from_path(file_path: str) -> Optional[np.ndarray]:
    """Load an image file from disk as a BGR numpy array."""
    return cv2.imread(str(file_path), cv2.IMREAD_COLOR)


def l2_normalize_list(vec: list[float] | np.ndarray) -> list[float]:
    """L2-normalize an embedding vector and round for compact JSON storage."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return [round(float(v), 6) for v in arr]


def _extract_bbox(facial_area: dict, img_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Convert DeepFace facial_area dict to clamped (x, y, w, h)."""
    h_img, w_img = img_shape[:2]
    x = max(0, int(facial_area.get('x', 0)))
    y = max(0, int(facial_area.get('y', 0)))
    w = max(0, min(int(facial_area.get('w', w_img)), w_img - x))
    h = max(0, min(int(facial_area.get('h', h_img)), h_img - y))
    return (x, y, w, h)


def extract_face_encoding(
    image_bgr: np.ndarray,
    model_name: str = DEEPFACE_MODEL_NAME,
    detector_backend: str = DEEPFACE_DETECTOR_BACKEND,
) -> tuple[Optional[list[float]], Optional[tuple[int, int, int, int]]]:
    """Detect the primary face using DeepFace and return (128-D CNN embedding, bbox)."""
    if image_bgr is None or image_bgr.size == 0:
        return None, None

    DeepFace = _get_deepface()
    try:
        reps = DeepFace.represent(
            img_path=image_bgr,
            model_name=model_name,
            detector_backend=detector_backend,
            enforce_detection=True,
            align=True,
        )
    except Exception:
        return None, None

    if not reps:
        return None, None

    # Pick largest detected face if multiple appear
    reps.sort(
        key=lambda r: int(r.get('facial_area', {}).get('w', 0)) * int(r.get('facial_area', {}).get('h', 0)),
        reverse=True,
    )
    primary = reps[0]
    embedding = l2_normalize_list(primary['embedding'])
    bbox = _extract_bbox(primary.get('facial_area', {}), image_bgr.shape)
    return embedding, bbox


def extract_embedding_from_aligned_face(
    face_bgr: np.ndarray,
    model_name: str = DEEPFACE_MODEL_NAME,
) -> Optional[list[float]]:
    """Extract a 128-D DeepFace CNN embedding from an already-cropped face ROI (skips detection)."""
    if face_bgr is None or face_bgr.size == 0:
        return None

    DeepFace = _get_deepface()
    try:
        reps = DeepFace.represent(
            img_path=face_bgr,
            model_name=model_name,
            detector_backend='skip',
            enforce_detection=False,
            align=False,
        )
    except Exception:
        return None

    if not reps:
        return None
    return l2_normalize_list(reps[0]['embedding'])


def extract_face_crop_bgr(
    image_bgr: np.ndarray,
    detector_backend: str = DEEPFACE_DETECTOR_BACKEND,
) -> tuple[Optional[np.ndarray], Optional[tuple[int, int, int, int]]]:
    """Detect and return the primary cropped BGR face region."""
    if image_bgr is None or image_bgr.size == 0:
        return None, None

    DeepFace = _get_deepface()
    try:
        faces = DeepFace.extract_faces(
            img_path=image_bgr,
            detector_backend=detector_backend,
            enforce_detection=True,
            align=True,
        )
        if faces:
            faces.sort(
                key=lambda f: int(f.get('facial_area', {}).get('w', 0)) * int(f.get('facial_area', {}).get('h', 0)),
                reverse=True,
            )
            best = faces[0]
            bbox = _extract_bbox(best.get('facial_area', {}), image_bgr.shape)
            x, y, w, h = bbox
            if w > 0 and h > 0:
                return image_bgr[y : y + h, x : x + w].copy(), bbox
    except Exception:
        pass

    # Fallback: OpenCV Haar cascade crop if DeepFace detector fails on small/blurry capture
    if not _FACE_CASCADE.empty():
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        boxes = _FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40))
        if len(boxes) > 0:
            boxes_list = sorted(
                [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in boxes],
                key=lambda b: b[2] * b[3],
                reverse=True,
            )
            x, y, w, h = boxes_list[0]
            return image_bgr[y : y + h, x : x + w].copy(), (x, y, w, h)
    return None, None


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two face embedding vectors."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def detect_and_match_faces(
    image_bgr: np.ndarray,
    known_students: list[tuple[int, str, str, list[float]]],
    threshold: float = SIMILARITY_THRESHOLD,
    model_name: str = DEEPFACE_MODEL_NAME,
    detector_backend: str = DEEPFACE_DETECTOR_BACKEND,
) -> list[dict]:
    """Detect faces via DeepFace CNN and match 128-D embeddings against known students."""
    if image_bgr is None or image_bgr.size == 0:
        return []

    DeepFace = _get_deepface()
    try:
        reps = DeepFace.represent(
            img_path=image_bgr,
            model_name=model_name,
            detector_backend=detector_backend,
            enforce_detection=True,
            align=True,
        )
    except Exception:
        return []

    results = []
    for rep in reps:
        encoding = l2_normalize_list(rep['embedding'])
        bbox = list(_extract_bbox(rep.get('facial_area', {}), image_bgr.shape))
        expected_dim = len(encoding)

        best_match = None
        best_score = -1.0
        for student_id, name, roll_number, known_enc in known_students:
            if not known_enc or len(known_enc) != expected_dim:
                continue
            score = cosine_similarity(encoding, known_enc)
            if score > best_score:
                best_score = score
                best_match = (student_id, name, roll_number)

        cosine_dist = round(max(0.0, 1.0 - max(best_score, 0.0)), 4)
        if best_match is not None and best_score >= threshold:
            results.append({
                'bbox': bbox,
                'matched': True,
                'student_id': best_match[0],
                'name': best_match[1],
                'roll_number': best_match[2],
                'confidence': round(best_score * 100.0, 1),
                'distance': cosine_dist,
                'model': f'DeepFace ({model_name})',
                'detector': detector_backend,
            })
        else:
            results.append({
                'bbox': bbox,
                'matched': False,
                'student_id': None,
                'name': 'Unknown',
                'roll_number': '',
                'confidence': round(max(best_score, 0.0) * 100.0, 1),
                'distance': cosine_dist,
                'model': f'DeepFace ({model_name})',
                'detector': detector_backend,
            })

    return results


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _iter_pb_fields(buf: bytes):
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field = tag >> 3
        wt = tag & 7
        if wt == 0:
            val, pos = _read_varint(buf, pos)
            yield field, wt, val
        elif wt == 2:
            ln, pos = _read_varint(buf, pos)
            yield field, wt, buf[pos : pos + ln]
            pos += ln
        elif wt == 5:
            yield field, wt, buf[pos : pos + 4]
            pos += 4
        elif wt == 1:
            yield field, wt, buf[pos : pos + 8]
            pos += 8
        else:
            break


def _parse_onnx_cnn_summary(onnx_path: Path, model_name: str, input_shape: str, embedding_dim: int) -> dict:
    """Parse an ONNX protobuf file to extract real CNN layers, shapes, and parameter counts."""
    data = onnx_path.read_bytes()
    graph_buf = None
    for f, wt, v in _iter_pb_fields(data):
        if f == 7 and wt == 2:
            graph_buf = v
            break
    if graph_buf is None:
        raise ValueError(f'Could not locate GraphProto in {onnx_path}')

    init_dims: dict[str, list[int]] = {}
    raw_nodes: list[dict] = []
    op_counts: dict[str, int] = {}

    for f, wt, v in _iter_pb_fields(graph_buf):
        if f == 1 and wt == 2:  # NodeProto
            inputs = []
            outputs = []
            name = ''
            op_type = ''
            for nf, nwt, nv in _iter_pb_fields(v):
                if nf == 1 and nwt == 2:
                    inputs.append(nv.decode('utf-8', 'replace'))
                elif nf == 2 and nwt == 2:
                    outputs.append(nv.decode('utf-8', 'replace'))
                elif nf == 3 and nwt == 2:
                    name = nv.decode('utf-8', 'replace')
                elif nf == 4 and nwt == 2:
                    op_type = nv.decode('utf-8', 'replace')
            raw_nodes.append({'name': name, 'op_type': op_type, 'inputs': inputs, 'outputs': outputs})
            op_counts[op_type] = op_counts.get(op_type, 0) + 1
        elif f == 5 and wt == 2:  # TensorProto initializer
            dims: list[int] = []
            tname = ''
            for tf, twt, tv in _iter_pb_fields(v):
                if tf == 1:
                    if twt == 0:
                        dims.append(int(tv))
                    elif twt == 2:
                        dpos = 0
                        while dpos < len(tv):
                            d, dpos = _read_varint(tv, dpos)
                            dims.append(int(d))
                elif tf == 8 and twt == 2:
                    tname = tv.decode('utf-8', 'replace')
            if tname and dims:
                init_dims[tname] = dims

    layers_info = []
    total_params = 0
    for dims in init_dims.values():
        prod = 1
        for d in dims:
            prod *= d
        total_params += prod

    for idx, node in enumerate(raw_nodes):
        node_params = 0
        weight_shapes = []
        for inp in node['inputs']:
            if inp in init_dims:
                dims = init_dims[inp]
                prod = 1
                for d in dims:
                    prod *= d
                node_params += prod
                weight_shapes.append('x'.join(str(d) for d in dims))

        config = f'weights: {", ".join(weight_shapes)}' if weight_shapes else ''
        out_label = node['outputs'][0] if node['outputs'] else '—'
        layers_info.append({
            'index': idx,
            'name': node['name'] or f"{node['op_type']}_{idx}",
            'type': node['op_type'],
            'output_shape': f'128-D' if idx == len(raw_nodes) - 1 else (weight_shapes[0] if weight_shapes else out_label.split('/')[-1][:28]),
            'config': config,
            'params': int(node_params),
            'trainable': False,
        })

    layer_type_breakdown = [
        {'type': k, 'count': v}
        for k, v in sorted(op_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    return {
        'model_name': f'DeepFace • {model_name} CNN',
        'backbone': model_name,
        'runtime': 'ONNX Runtime (Pre-trained)',
        'architecture_family': 'Inception-ResNet v1 (Pre-trained Deep CNN)',
        'input_shape': input_shape,
        'embedding_dim': embedding_dim,
        'total_layers': len(layers_info),
        'total_parameters': int(total_params),
        'trainable_parameters': 0,
        'non_trainable_parameters': int(total_params),
        'layer_type_breakdown': layer_type_breakdown,
        'layers': layers_info,
    }


def get_deepface_cnn_summary(model_name: str = DEEPFACE_MODEL_NAME) -> dict:
    """Inspect the real DeepFace ONNX CNN graph and return layer-by-layer architecture & counts."""
    import json

    if model_name in _CACHED_CNN_SUMMARY:
        return _CACHED_CNN_SUMMARY[model_name]

    cache_path = get_model_dir() / CNN_SUMMARY_FILENAME
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding='utf-8'))
            if cached.get('backbone') == model_name and cached.get('layers'):
                _CACHED_CNN_SUMMARY[model_name] = cached
                return cached
        except (json.JSONDecodeError, OSError):
            pass

    onnx_filename = f'{model_name.lower()}_weights.onnx'
    onnx_path = Path.home() / '.deepface' / 'weights' / onnx_filename
    if not onnx_path.exists():
        DeepFace = _get_deepface()
        client = DeepFace.build_model(task='facial_recognition', model_name=model_name)
        input_shape = str(getattr(client, 'input_shape', (160, 160)))
        output_shape = str(getattr(client, 'output_shape', EMBEDDING_DIM))
    else:
        input_shape = '(160, 160)'
        output_shape = str(EMBEDDING_DIM)

    emb_dim = int(output_shape) if str(output_shape).isdigit() else EMBEDDING_DIM
    summary = _parse_onnx_cnn_summary(onnx_path, model_name, input_shape, emb_dim)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    _CACHED_CNN_SUMMARY[model_name] = summary
    return summary
