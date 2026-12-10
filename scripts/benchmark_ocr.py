"""Benchmark OCR backends (EasyOCR vs PaddleOCR) on CPU for accuracy and latency."""

# ruff: noqa: E402
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.ocr import (
    available_ocr_backends,
    evaluate_ocr_predictions,
    get_ocr_backend,
    matches_room_patterns,
)  # noqa: E402


def _generate_synthetic_sign_benchmark() -> tuple[list[tuple[str, np.ndarray]], dict[str, list[str]]]:
    """Generate clean test frames with realistic indoor room signs for CPU speed/sanity benchmark."""
    labels = ["ROOM 101", "A-204", "LAB 3", "EXIT", "WARD 4B"]
    frames: list[tuple[str, np.ndarray]] = []
    gt: dict[str, list[str]] = {}
    for idx, text in enumerate(labels):
        img = np.full((360, 640, 3), 215, dtype=np.uint8)
        cv2.rectangle(img, (150, 100), (490, 230), (245, 245, 245), -1)
        cv2.rectangle(img, (150, 100), (490, 230), (30, 41, 59), 4)
        cv2.putText(img, text, (185, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.45, (15, 23, 42), 4, cv2.LINE_AA)
        fid = f"frame_{idx:02d}"
        frames.append((fid, img))
        gt[fid] = [text]
    return frames, gt


def main() -> None:
    backends = available_ocr_backends()
    print("OCR Backend Availability:", json.dumps(backends, indent=2))
    frames, gt = _generate_synthetic_sign_benchmark()

    for name, info in backends.items():
        if not info["available"]:
            print(f"[{name}] Skipped: {info['message']}")
            continue
        backend = get_ocr_backend(name)
        # Warm-up (excludes one-time weight load)
        _ = backend.detect(frames[0][1])

        preds: dict[str, list[str]] = {}
        t0 = time.perf_counter()
        for fid, img in frames:
            boxes = backend.detect(img)
            preds[fid] = [
                b.normalized_text for b in boxes if b.confidence >= 0.35 and matches_room_patterns(b.normalized_text)
            ]
        elapsed = time.perf_counter() - t0
        metrics = evaluate_ocr_predictions(preds, gt)
        print(
            f"[{name}] CPU Latency: {(elapsed * 1000.0) / len(frames):.1f} ms/frame | "
            f"Precision: {metrics['precision']:.3f} | Recall: {metrics['recall']:.3f} | F1: {metrics['f1']:.3f}"
        )


if __name__ == "__main__":
    main()
