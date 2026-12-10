from __future__ import annotations
from functools import lru_cache

OBSTACLE_CLASSES = {
    "person",
    "car",
    "bicycle",
    "motorcycle",
    "bus",
    "truck",
    "chair",
    "table",
    "bench",
    "dog",
    "train",
    "boat",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "suitcase",
    "skateboard",
    "surfboard",
    "sports ball",
    "bottle",
    "cup",
    "bowl",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "refrigerator",
    "stop sign",
    "fire hydrant",
    "parking meter",
    "traffic light",
}


def filter_detection_records(records, confidence: float = 0.25, classes=None):
    """Pure record filter used by the UI and unit tests."""
    allowed = None if classes is None else {str(name).lower() for name in classes}
    return [
        dict(record)
        for record in records
        if float(record.get("confidence", 0.0)) >= confidence
        and (allowed is None or str(record.get("class_name", "")).lower() in allowed)
    ]


def summarize_detections(records, model_name=""):
    """Return stable count and class-count fields independent of model internals."""
    counts = {}
    for record in records:
        name = str(record.get("class_name", "unknown"))
        counts[name] = counts.get(name, 0) + 1
    return {"detections": list(records), "counts": counts, "total": len(records), "model": model_name}


@lru_cache(maxsize=2)
def load_yolo(model_name: str = "yolo11n.pt"):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("YOLO is optional. Install it with pip install -r requirements-vision.txt.") from exc
    try:
        return YOLO(model_name)
    except Exception as exc:
        raise RuntimeError(f"Could not load YOLO model '{model_name}': {exc}") from exc


def detect_objects(image_rgb, confidence: float = 0.35, classes=None, model_name: str = "yolo11n.pt"):
    """Run cached Ultralytics YOLO and return normalized, reusable detection records."""
    import cv2

    model = load_yolo(model_name)
    try:
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        results = model.predict(source=image_bgr, conf=float(confidence), verbose=False)
    except Exception as exc:
        raise RuntimeError(f"YOLO inference failed: {exc}") from exc
    result = results[0]
    names = result.names
    records = []
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = str(names[class_id])
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            records.append(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": float(box.conf.item()),
                    "box": [float(v) for v in xyxy],
                    "obstacle": class_name.lower() in OBSTACLE_CLASSES,
                }
            )
    records = filter_detection_records(records, confidence, classes)
    return summarize_detections(records, model_name)
