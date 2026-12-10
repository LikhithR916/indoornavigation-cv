"""Room number & signage OCR (EasyOCR / PaddleOCR), pattern filtering, multi-frame voting, and 3D attachment."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
import re
import time
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from config import CONFIG
from modules.slam.base import KeyframeData, MapResult


@dataclass
class OCRBox:
    """Single OCR detection in a keyframe."""

    text: str
    normalized_text: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    center_xy: tuple[float, float]


def normalize_sign_text(text: str) -> str:
    """Normalize room signage text for multi-frame voting and matching."""
    cleaned = re.sub(r"[^A-Za-z0-9\-\s]", " ", str(text or "")).upper()
    cleaned = re.sub(r"\s*-\s*", "-", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def matches_room_patterns(text: str, patterns: Sequence[str] | None = None) -> bool:
    """Check whether normalized text matches any configured room/sign regex pattern."""
    norm = normalize_sign_text(text)
    if not norm or len(norm) < 2:
        return False
    pats = list(patterns) if patterns is not None else list(CONFIG.default_room_patterns)
    if not pats:
        return True
    for pat in pats:
        try:
            if re.search(pat, norm, flags=re.IGNORECASE):
                return True
        except re.error:
            continue
    return False


class BaseOCRBackend(ABC):
    name: str = "base"

    @classmethod
    @abstractmethod
    def is_available(cls) -> tuple[bool, str]: ...

    @abstractmethod
    def detect(self, image_rgb: np.ndarray) -> list[OCRBox]: ...


@lru_cache(maxsize=1)
def _load_easyocr_reader():
    import easyocr

    from config import BASE_DIR

    ocr_dir = BASE_DIR / "models" / "easyocr"
    ocr_dir.mkdir(parents=True, exist_ok=True)
    return easyocr.Reader(
        ["en"],
        gpu=False,
        verbose=False,
        model_storage_directory=str(ocr_dir),
        user_network_directory=str(ocr_dir),
    )


class EasyOCRBackend(BaseOCRBackend):
    name = "easyocr"

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        try:
            import easyocr  # noqa: F401

            return True, "EasyOCR installed (CPU)"
        except ImportError as exc:
            return False, f"EasyOCR not installed: {exc}"

    def detect(self, image_rgb: np.ndarray) -> list[OCRBox]:
        reader = _load_easyocr_reader()
        results = reader.readtext(image_rgb, detail=1, paragraph=False)
        boxes: list[OCRBox] = []
        for quad, text, conf in results:
            pts = np.asarray(quad, dtype=np.float32)
            x1, y1 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
            x2, y2 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
            norm = normalize_sign_text(text)
            if norm:
                boxes.append(
                    OCRBox(
                        text=str(text).strip(),
                        normalized_text=norm,
                        confidence=float(conf),
                        bbox_xyxy=(x1, y1, x2, y2),
                        center_xy=((x1 + x2) * 0.5, (y1 + y2) * 0.5),
                    )
                )
        return boxes


@lru_cache(maxsize=1)
def _load_paddleocr_reader():
    from paddleocr import PaddleOCR

    return PaddleOCR(use_angle_cls=True, lang="en", use_gpu=False, show_log=False)


class PaddleOCRBackend(BaseOCRBackend):
    name = "paddleocr"

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        try:
            import paddleocr  # noqa: F401

            return True, "PaddleOCR installed (CPU)"
        except ImportError as exc:
            return False, f"PaddleOCR not installed: {exc}"

    def detect(self, image_rgb: np.ndarray) -> list[OCRBox]:
        reader = _load_paddleocr_reader()
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        raw = reader.ocr(bgr, cls=True)
        boxes: list[OCRBox] = []
        for line in raw or []:
            if not line:
                continue
            for item in line:
                quad, (text, conf) = item
                pts = np.asarray(quad, dtype=np.float32)
                x1, y1 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
                x2, y2 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
                norm = normalize_sign_text(text)
                if norm:
                    boxes.append(
                        OCRBox(
                            text=str(text).strip(),
                            normalized_text=norm,
                            confidence=float(conf),
                            bbox_xyxy=(x1, y1, x2, y2),
                            center_xy=((x1 + x2) * 0.5, (y1 + y2) * 0.5),
                        )
                    )
        return boxes


def get_ocr_backend(engine: str = "auto") -> BaseOCRBackend:
    """Return requested or best available OCR backend."""
    choice = str(engine or "auto").strip().lower()
    if choice == "paddleocr":
        ok, msg = PaddleOCRBackend.is_available()
        if not ok:
            raise RuntimeError(msg)
        return PaddleOCRBackend()
    if choice == "easyocr":
        ok, msg = EasyOCRBackend.is_available()
        if not ok:
            raise RuntimeError(msg)
        return EasyOCRBackend()
    for cls in (PaddleOCRBackend, EasyOCRBackend):
        ok, _ = cls.is_available()
        if ok:
            return cls()
    raise RuntimeError("No OCR backend installed. Install easyocr or paddleocr.")


def available_ocr_backends() -> dict[str, dict[str, str | bool]]:
    return {
        "paddleocr": dict(zip(("available", "message"), PaddleOCRBackend.is_available())),
        "easyocr": dict(zip(("available", "message"), EasyOCRBackend.is_available())),
    }


def _estimate_detection_3d(
    kf: KeyframeData,
    box: OCRBox,
    map_result: MapResult,
) -> np.ndarray:
    """Estimate 3D position of a detected sign from nearby 3D keypoints or ray offset."""
    if len(kf.keypoints_xy) > 0 and len(kf.kp_to_point3d) == len(kf.keypoints_xy):
        x1, y1, x2, y2 = box.bbox_xyxy
        pad = 24.0
        in_box = (
            (kf.keypoints_xy[:, 0] >= x1 - pad)
            & (kf.keypoints_xy[:, 0] <= x2 + pad)
            & (kf.keypoints_xy[:, 1] >= y1 - pad)
            & (kf.keypoints_xy[:, 1] <= y2 + pad)
            & (kf.kp_to_point3d >= 0)
        )
        pt_indices = kf.kp_to_point3d[in_box]
        pt_indices = pt_indices[(pt_indices >= 0) & (pt_indices < len(map_result.point_cloud.xyz))]
        if pt_indices.size > 0:
            return np.median(map_result.point_cloud.xyz[pt_indices], axis=0).astype(np.float64)

    # Fallback: project along camera ray by nominal wall distance from keyframe pose
    intr = map_result.intrinsics.scaled(kf.width, kf.height)
    cx_off = (box.center_xy[0] - intr.cx) / max(intr.fx, 1.0)
    cy_off = (box.center_xy[1] - intr.cy) / max(intr.fy, 1.0)
    ray_cam = np.array([cx_off, cy_off, 1.0], dtype=np.float64)
    ray_cam /= max(float(np.linalg.norm(ray_cam)), 1e-9)
    ray_world = kf.rotation_cw.T @ ray_cam
    offset = 1.5 * (1.0 if map_result.is_scale_calibrated else max(0.2, map_result.scale_factor))
    return (kf.position_xyz + ray_world * offset).astype(np.float64)


def detect_room_signs_in_map(
    map_result: MapResult,
    patterns: Sequence[str] | None = None,
    engine: str = "auto",
    min_confidence: float = 0.40,
    cluster_radius: float = 3.5,
    backend: BaseOCRBackend | None = None,
) -> dict[str, Any]:
    """Run OCR over map keyframes, filter by patterns, triangulate/vote across frames."""
    ocr = backend or get_ocr_backend(engine)
    started = time.perf_counter()
    raw_observations: list[dict[str, Any]] = []

    for kf in map_result.keyframes:
        bgr = cv2.imread(kf.image_path, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        boxes = ocr.detect(rgb)
        for box in boxes:
            if box.confidence < min_confidence:
                continue
            if not matches_room_patterns(box.normalized_text, patterns):
                continue
            pos3d = _estimate_detection_3d(kf, box, map_result)
            raw_observations.append(
                {
                    "text": box.text,
                    "normalized_text": box.normalized_text,
                    "confidence": box.confidence,
                    "keyframe_id": kf.keyframe_id,
                    "kf": kf,
                    "center_xy": box.center_xy,
                    "position_xyz": pos3d,
                }
            )

    # Multi-frame voting & spatial clustering by normalized_text
    clusters: list[dict[str, Any]] = []
    eff_radius = cluster_radius if map_result.is_scale_calibrated else max(1.0, cluster_radius)
    for obs in raw_observations:
        matched_cluster = None
        for cl in clusters:
            if cl["normalized_text"] == obs["normalized_text"]:
                dist = float(np.linalg.norm(np.mean(cl["_positions"], axis=0) - obs["position_xyz"]))
                if dist <= eff_radius:
                    matched_cluster = cl
                    break
        if matched_cluster is None:
            clusters.append(
                {
                    "text": obs["text"],
                    "normalized_text": obs["normalized_text"],
                    "_confs": [obs["confidence"]],
                    "_positions": [obs["position_xyz"]],
                    "_kfs": [(obs["kf"], obs["center_xy"])],
                    "source_keyframes": [obs["keyframe_id"]],
                }
            )
        else:
            matched_cluster["_confs"].append(obs["confidence"])
            matched_cluster["_positions"].append(obs["position_xyz"])
            matched_cluster["_kfs"].append((obs["kf"], obs["center_xy"]))
            if obs["keyframe_id"] not in matched_cluster["source_keyframes"]:
                matched_cluster["source_keyframes"].append(obs["keyframe_id"])

    merged: list[dict[str, Any]] = []
    for cl in clusters:
        frame_cnt = len(cl["source_keyframes"])
        mean_conf = float(np.mean(cl["_confs"]))
        # Multi-frame consensus confidence boost
        voted_conf = min(0.99, mean_conf + 0.08 * max(0, frame_cnt - 1))

        # Triangulate from first & last distinct keyframe observations when baseline exists
        pos_xyz = np.median(np.asarray(cl["_positions"], dtype=np.float64), axis=0)
        if len(cl["_kfs"]) >= 2:
            kf_a, uv_a = cl["_kfs"][0]
            kf_b, uv_b = cl["_kfs"][-1]
            if float(np.linalg.norm(kf_b.position_xyz - kf_a.position_xyz)) > 0.15:
                K_a = map_result.intrinsics.scaled(kf_a.width, kf_a.height).camera_matrix()
                K_b = map_result.intrinsics.scaled(kf_b.width, kf_b.height).camera_matrix()
                P_a = K_a @ np.hstack([kf_a.rotation_cw, kf_a.translation_cw.reshape(3, 1)])
                P_b = K_b @ np.hstack([kf_b.rotation_cw, kf_b.translation_cw.reshape(3, 1)])
                pt4 = cv2.triangulatePoints(
                    P_a,
                    P_b,
                    np.array([[uv_a[0]], [uv_a[1]]], dtype=np.float64),
                    np.array([[uv_b[0]], [uv_b[1]]], dtype=np.float64),
                )
                if abs(float(pt4[3, 0])) > 1e-6:
                    tri = (pt4[:3, 0] / pt4[3, 0]).astype(np.float64)
                    # Sanity check triangulation distance from cameras
                    if float(np.linalg.norm(tri - kf_a.position_xyz)) < 25.0:
                        pos_xyz = tri

        merged.append(
            {
                "text": cl["text"],
                "normalized_text": cl["normalized_text"],
                "confidence": round(voted_conf, 4),
                "frame_count": frame_cnt,
                "source_keyframes": cl["source_keyframes"],
                "position_xyz": [round(float(v), 3) for v in pos_xyz],
                "nearest_node_id": "",
                "admin_confirmed": False,
            }
        )

    # Deduplicate partial clipped reads (e.g. '204', 'M204', 'OOM 204' -> 'ROOM 204') near same 3D locus
    merged.sort(key=lambda item: (len(item["normalized_text"]), item["frame_count"], item["confidence"]), reverse=True)
    deduped: list[dict[str, Any]] = []
    sub_radius = max(eff_radius * 1.5, 2.2)
    for item in merged:
        compact = re.sub(r"[\s\-]", "", item["normalized_text"])
        parent = None
        for kept in deduped:
            k_compact = re.sub(r"[\s\-]", "", kept["normalized_text"])
            if len(compact) < len(k_compact) and len(compact) >= 2 and compact in k_compact:
                d = float(np.linalg.norm(np.asarray(kept["position_xyz"]) - np.asarray(item["position_xyz"])))
                if d <= sub_radius:
                    parent = kept
                    break
        if parent is not None:
            for kfid in item["source_keyframes"]:
                if kfid not in parent["source_keyframes"]:
                    parent["source_keyframes"].append(kfid)
            parent["frame_count"] = len(parent["source_keyframes"])
            parent["confidence"] = round(min(0.99, max(parent["confidence"], item["confidence"]) + 0.03), 4)
        else:
            deduped.append(item)

    deduped.sort(key=lambda item: (item["frame_count"], item["confidence"]), reverse=True)
    elapsed = time.perf_counter() - started
    return {
        "engine": ocr.name,
        "detections": deduped,
        "raw_count": len(raw_observations),
        "elapsed_s": round(elapsed, 2),
        "ms_per_frame": round((elapsed * 1000.0) / max(len(map_result.keyframes), 1), 1),
    }


def evaluate_ocr_predictions(
    predictions_by_frame: Mapping[str, Sequence[str]],
    ground_truth_by_frame: Mapping[str, Sequence[str]],
) -> dict[str, float | int]:
    """Compute exact precision, recall, and F1 on normalized sign strings over labelled frames."""
    tp = 0
    fp = 0
    fn = 0
    all_frames = sorted(set(predictions_by_frame.keys()) | set(ground_truth_by_frame.keys()))
    for fid in all_frames:
        preds = {normalize_sign_text(t) for t in predictions_by_frame.get(fid, []) if normalize_sign_text(t)}
        truth = {normalize_sign_text(t) for t in ground_truth_by_frame.get(fid, []) if normalize_sign_text(t)}
        tp += len(preds & truth)
        fp += len(preds - truth)
        fn += len(truth - preds)

    precision = tp / max(tp + fp, 1) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / max(tp + fn, 1) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "frames": len(all_frames),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }
