"""Multi-stage OpenCV QR anchor detector with adaptive threshold, CLAHE, and 2x upscale fallback."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class QRDetection:
    """Decoded QR marker payload and approximate horizontal bearing in camera frame."""

    payload: str
    bearing_deg: float | None
    stage: str


def _bearing_from_points(points: np.ndarray | None, width: int, hfov_deg: float = 60.0) -> float | None:
    if points is None or width <= 0:
        return None
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.size == 0:
        return None
    cx = float(np.mean(pts[:, 0]))
    offset = (cx - (width * 0.5)) / (width * 0.5)
    return round(float(offset * (hfov_deg * 0.5)), 2)


def detect_qr_anchor(image_rgb: np.ndarray, hfov_deg: float = 60.0) -> QRDetection | None:
    """Detect and decode a QR code using 4 progressive preprocessing stages."""
    if image_rgb is None or image_rgb.ndim < 2 or min(image_rgb.shape[:2]) < 24:
        return None

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb
    h, w = gray.shape[:2]
    detector = cv2.QRCodeDetector()

    # Stage 1: raw grayscale
    data, points, _ = detector.detectAndDecode(gray)
    if data and str(data).strip():
        return QRDetection(str(data).strip(), _bearing_from_points(points, w, hfov_deg), "raw")

    # Stage 2: adaptive Gaussian threshold
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 4)
    data, points, _ = detector.detectAndDecode(thresh)
    if data and str(data).strip():
        return QRDetection(str(data).strip(), _bearing_from_points(points, w, hfov_deg), "adaptive_threshold")

    # Stage 3: CLAHE contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    data, points, _ = detector.detectAndDecode(enhanced)
    if data and str(data).strip():
        return QRDetection(str(data).strip(), _bearing_from_points(points, w, hfov_deg), "clahe")

    # Stage 4: 2x cubic upscale (only when frame isn't already huge)
    if max(h, w) <= 1280:
        zoomed = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        data, points, _ = detector.detectAndDecode(zoomed)
        if data and str(data).strip():
            return QRDetection(str(data).strip(), _bearing_from_points(points, w * 2, hfov_deg), "upscale_2x")

    return None
