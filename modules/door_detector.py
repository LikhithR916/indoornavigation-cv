"""Visual doorway and entrance detection from keyframe geometry and optional segmentation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

from modules.slam.base import KeyframeData, MapResult


@dataclass
class DoorDetection:
    """Single detected doorway or architectural entrance in an image frame."""

    bbox_xyxy: tuple[float, float, float, float]
    center_xy: tuple[float, float]
    confidence: float
    bearing_deg: float
    category: str = "Entrance / Exit"
    source: str = "geometry"


def _vertical_edge_peaks(
    gray: np.ndarray,
    min_height_ratio: float = 0.38,
    min_separation_px: int = 24,
) -> list[int]:
    """Find strong vertical architectural edge column positions in grayscale image."""
    h, w = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = np.abs(cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3))
    vert_dom = np.maximum(0.0, gx - 0.65 * gy)

    # Strong vertical continuity in upper-middle to lower span (door jambs)
    y0 = int(0.05 * h)
    y1 = int(0.95 * h)
    roi = vert_dom[y0:y1, :]
    thresh = max(18.0, float(np.percentile(roi, 88)))
    col_coverage = np.mean(roi > thresh, axis=0)
    col_strength = np.mean(roi, axis=0)

    # Suppress image border edges
    margin = max(6, int(0.03 * w))
    col_coverage[:margin] = 0.0
    col_coverage[-margin:] = 0.0

    # Smooth slightly along x so double-edges on a door frame merge into one jamb peak
    kernel_w = max(3, int(0.015 * w) | 1)
    smoothed = np.convolve(col_coverage, np.ones(kernel_w) / kernel_w, mode="same")
    peaks: list[tuple[int, float]] = []
    radius = max(4, min_separation_px // 3)
    for x in range(margin, w - margin):
        val = float(smoothed[x])
        if val < min_height_ratio * 0.52 and float(col_coverage[x]) < min_height_ratio:
            continue
        left = max(margin, x - radius)
        right = min(w - margin, x + radius + 1)
        if col_coverage[x] >= np.max(col_coverage[left:right]) - 1e-6:
            peaks.append((x, float(col_coverage[x] * (1.0 + 0.015 * col_strength[x]))))

    # Non-maximum suppression keeping strongest jamb lines
    peaks.sort(key=lambda item: item[1], reverse=True)
    selected: list[int] = []
    for x, _ in peaks:
        if all(abs(x - sx) >= min_separation_px // 2 for sx in selected):
            selected.append(x)
        if len(selected) >= 12:
            break
    selected.sort()
    return selected


def _score_doorway_pair(
    gray: np.ndarray,
    x1: int,
    x2: int,
    edges_canny: np.ndarray,
) -> tuple[float, tuple[float, float, float, float]] | None:
    """Score a candidate pair of vertical jamb columns (x1, x2) as an architectural doorway."""
    h, w = gray.shape[:2]
    box_w = x2 - x1
    if box_w < max(24, int(0.08 * w)) or box_w > int(0.72 * w):
        return None

    # Find top lintel row in upper 55% using horizontal gradient energy between x1..x2
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    gy = np.abs(cv2.Sobel(blur[:, x1:x2], cv2.CV_32F, 0, 1, ksize=3))
    row_energy = np.mean(gy, axis=1)
    y_top_limit = max(2, int(0.50 * h))

    # Check if top edge of doorway is inside frame or exits top of image cleanly
    best_top_row = int(np.argmax(row_energy[:y_top_limit])) if y_top_limit > 4 else 0
    lintel_score = float(row_energy[best_top_row]) / max(float(np.mean(row_energy)) + 1e-5, 1.0)
    top_band = gy[max(0, best_top_row - 2) : min(h, best_top_row + 3), :]
    lintel_coverage = float(np.mean(np.max(top_band, axis=0) > np.percentile(gy, 80))) if top_band.size else 0.0
    if lintel_score > 1.65 and lintel_coverage > 0.55 and best_top_row > int(0.03 * h) and best_top_row < int(0.32 * h):
        y_top = best_top_row
    else:
        y_top = int(0.04 * h)

    # Doorways typically extend near the bottom of frame when approached
    y_bottom = int(0.95 * h)
    if y_bottom - y_top < int(0.45 * h):
        return None
    aspect = float(y_bottom - y_top) / float(max(box_w, 1))
    if aspect < 1.15 or aspect > 4.8:
        return None

    # Interior vs flanking strips brightness/edge separation check
    interior = gray[y_top:y_bottom, x1 + max(4, box_w // 8) : x2 - max(4, box_w // 8)]
    if interior.size == 0:
        return None

    flank_w = max(8, min(box_w // 2, x1, w - x2))
    flank_means: list[float] = []
    if x1 >= 8:
        flank_means.append(float(np.mean(gray[y_top:y_bottom, max(0, x1 - flank_w) : x1])))
    if w - x2 >= 8:
        flank_means.append(float(np.mean(gray[y_top:y_bottom, x2 : min(w, x2 + flank_w)])))
    if not flank_means:
        return None

    int_mean = float(np.mean(interior))
    flank_mean = float(np.mean(flank_means))
    intensity_sep = abs(flank_mean - int_mean) / 255.0

    # Vertical edge support near x1 and x2
    band = 3
    e_left = float(np.mean(edges_canny[y_top:y_bottom, max(0, x1 - band) : min(w, x1 + band + 1)] > 0))
    e_right = float(np.mean(edges_canny[y_top:y_bottom, max(0, x2 - band) : min(w, x2 + band + 1)] > 0))
    jamb_support = min(e_left, e_right)
    avg_support = 0.5 * (e_left + e_right)

    # Ideal doorway aspect ratio centered ~ 2.0 (standard 0.9m x 2.0m door)
    aspect_bonus = max(0.0, 1.0 - abs(aspect - 2.05) / 2.2)

    score = (
        0.42 * min(1.0, avg_support * 2.2)
        + 0.25 * min(1.0, jamb_support * 2.5)
        + 0.23 * min(1.0, intensity_sep * 4.0)
        + 0.10 * aspect_bonus
    )
    if jamb_support < 0.08 or (intensity_sep < 0.035 and avg_support < 0.22):
        return None

    bbox = (float(x1), float(y_top), float(x2), float(y_bottom))
    return float(min(0.95, score)), bbox


def _doors_from_segmentation(
    segmentation: dict[str, Any],
    width: int,
    hfov_deg: float,
    min_area_ratio: float = 0.035,
) -> list[DoorDetection]:
    """Extract door bounding boxes from ADE20K segmentation result when available."""
    class_map = segmentation.get("class_map")
    id2label = segmentation.get("id2label", {})
    if class_map is None:
        return []
    door_ids = [int(cid) for cid, name in id2label.items() if "door" in str(name).lower()]
    if not door_ids:
        return []
    mask = np.isin(class_map, door_ids).astype(np.uint8)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    img_area = float(class_map.shape[0] * class_map.shape[1])
    detections: list[DoorDetection] = []
    for idx in range(1, n_labels):
        x, y, bw, bh, area = stats[idx]
        if area / max(img_area, 1.0) < min_area_ratio:
            continue
        aspect = float(bh) / float(max(bw, 1))
        if aspect < 1.05 or aspect > 5.0:
            continue
        cx = float(x + bw * 0.5)
        cy = float(y + bh * 0.5)
        bearing = ((cx - 0.5 * width) / max(0.5 * width, 1.0)) * (hfov_deg * 0.5)
        conf = float(min(0.96, 0.55 + 1.8 * (area / img_area)))
        detections.append(
            DoorDetection(
                bbox_xyxy=(float(x), float(y), float(x + bw), float(y + bh)),
                center_xy=(cx, cy),
                confidence=round(conf, 4),
                bearing_deg=round(float(bearing), 2),
                category="Doorway",
                source="segformer",
            )
        )
    return detections


def detect_doors_in_frame(
    image_rgb: np.ndarray,
    hfov_deg: float = 65.0,
    min_confidence: float = 0.40,
    segmentation: dict[str, Any] | None = None,
) -> list[DoorDetection]:
    """Detect visible architectural doorways / entrances in a camera frame."""
    if image_rgb is None or image_rgb.size == 0:
        return []
    h, w = image_rgb.shape[:2]
    if h < 64 or w < 64:
        return []

    candidates: list[DoorDetection] = []
    if segmentation is not None:
        candidates.extend(_doors_from_segmentation(segmentation, w, hfov_deg))

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 45, 130)
    peaks = _vertical_edge_peaks(gray, min_separation_px=max(24, int(0.06 * w)))

    geom_cands: list[DoorDetection] = []
    for i in range(len(peaks)):
        for j in range(i + 1, len(peaks)):
            scored = _score_doorway_pair(gray, peaks[i], peaks[j], edges)
            if scored is None:
                continue
            conf, bbox = scored
            if conf < min_confidence:
                continue
            cx = 0.5 * (bbox[0] + bbox[2])
            cy = 0.5 * (bbox[1] + bbox[3])
            bearing = ((cx - 0.5 * w) / max(0.5 * w, 1.0)) * (hfov_deg * 0.5)
            geom_cands.append(
                DoorDetection(
                    bbox_xyxy=bbox,
                    center_xy=(round(cx, 1), round(cy, 1)),
                    confidence=round(conf, 4),
                    bearing_deg=round(float(bearing), 2),
                    category="Doorway",
                    source="geometry",
                )
            )

    # Suppress overlapping geometry candidates (prefer highest confidence)
    geom_cands.sort(key=lambda d: d.confidence, reverse=True)
    kept_geom: list[DoorDetection] = []
    for cand in geom_cands:
        x1, _, x2, _ = cand.bbox_xyxy
        overlap = False
        for prev in kept_geom:
            px1, _, px2, _ = prev.bbox_xyxy
            inter = max(0.0, min(x2, px2) - max(x1, px1))
            union = max(1e-5, max(x2, px2) - min(x1, px1))
            if inter / union > 0.35:
                overlap = True
                break
        if not overlap:
            kept_geom.append(cand)
        if len(kept_geom) >= 2:
            break

    # Fuse semantic segmentation + geometry when both agree horizontally
    for gc in kept_geom:
        merged = False
        for sc in candidates:
            inter = max(0.0, min(gc.bbox_xyxy[2], sc.bbox_xyxy[2]) - max(gc.bbox_xyxy[0], sc.bbox_xyxy[0]))
            union = max(1e-5, max(gc.bbox_xyxy[2], sc.bbox_xyxy[2]) - min(gc.bbox_xyxy[0], sc.bbox_xyxy[0]))
            if inter / union > 0.35:
                sc.confidence = round(min(0.99, max(sc.confidence, gc.confidence) + 0.10), 4)
                sc.source = "segformer+geometry"
                merged = True
                break
        if not merged:
            candidates.append(gc)

    candidates.sort(key=lambda d: d.confidence, reverse=True)
    return candidates


def _estimate_door_3d(
    kf: KeyframeData,
    door: DoorDetection,
    map_result: MapResult,
    default_depth_m: float = 1.6,
) -> np.ndarray:
    """Estimate 3D doorway position in map coordinates from keyframe ray & nearby points."""
    K = map_result.intrinsics.scaled(kf.width, kf.height).camera_matrix()
    K_inv = np.linalg.inv(K)
    uv1 = np.array([door.center_xy[0], door.center_xy[1], 1.0], dtype=np.float64)
    ray_cam = K_inv @ uv1
    ray_cam /= max(float(np.linalg.norm(ray_cam)), 1e-9)
    ray_world = kf.rotation_cw.T @ ray_cam
    cam_pos = kf.position_xyz

    pts = map_result.point_cloud.xyz
    if len(pts) >= 5:
        vecs = pts - cam_pos
        proj = vecs @ ray_world
        valid = (proj > 0.4) & (proj < 6.0)
        if np.any(valid):
            cand = vecs[valid]
            cand_proj = proj[valid]
            perp = np.linalg.norm(cand - np.outer(cand_proj, ray_world), axis=1)
            close = perp < 0.65
            if np.any(close):
                depth = float(np.median(cand_proj[close]))
                return cam_pos + ray_world * depth

    return cam_pos + ray_world * default_depth_m


def detect_doors_in_map(
    map_result: MapResult,
    min_confidence: float = 0.45,
    cluster_radius: float = 1.6,
) -> list[dict[str, Any]]:
    """Detect and cluster architectural doorways across all SLAM map keyframes."""
    if not map_result.keyframes:
        return []

    raw_obs: list[dict[str, Any]] = []
    hfov_deg = math.degrees(
        2.0 * math.atan2(max(float(map_result.intrinsics.width), 1.0), 2.0 * max(float(map_result.intrinsics.fx), 1.0))
    )
    for kf in map_result.keyframes:
        bgr = cv2.imread(kf.image_path)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for d in detect_doors_in_frame(rgb, hfov_deg=hfov_deg, min_confidence=min_confidence):
            pos3d = _estimate_door_3d(kf, d, map_result)
            raw_obs.append(
                {
                    "confidence": d.confidence,
                    "source": d.source,
                    "bearing_deg": d.bearing_deg,
                    "keyframe_id": kf.keyframe_id,
                    "position_xyz": pos3d,
                }
            )

    eff_radius = cluster_radius if map_result.is_scale_calibrated else max(0.8, cluster_radius)
    clusters: list[dict[str, Any]] = []
    for obs in raw_obs:
        matched = None
        for cl in clusters:
            mean_pos = np.mean(cl["_positions"], axis=0)
            if float(np.linalg.norm(mean_pos[:2] - obs["position_xyz"][:2])) <= eff_radius:
                matched = cl
                break
        if matched is None:
            clusters.append(
                {
                    "_confs": [obs["confidence"]],
                    "_positions": [obs["position_xyz"]],
                    "source_keyframes": [obs["keyframe_id"]],
                    "source": obs["source"],
                }
            )
        else:
            matched["_confs"].append(obs["confidence"])
            matched["_positions"].append(obs["position_xyz"])
            if obs["keyframe_id"] not in matched["source_keyframes"]:
                matched["source_keyframes"].append(obs["keyframe_id"])

    merged: list[dict[str, Any]] = []
    for idx, cl in enumerate(clusters, start=1):
        frame_cnt = len(cl["source_keyframes"])
        voted_conf = min(0.98, float(np.mean(cl["_confs"])) + 0.06 * max(0, frame_cnt - 1))
        pos = np.median(np.asarray(cl["_positions"], dtype=np.float64), axis=0)
        merged.append(
            {
                "label": f"Doorway {idx}",
                "category": "Entrance / Exit",
                "confidence": round(voted_conf, 4),
                "frame_count": frame_cnt,
                "source_keyframes": cl["source_keyframes"],
                "position_xyz": [round(float(v), 3) for v in pos],
                "source": cl["source"],
            }
        )
    merged.sort(key=lambda item: (item["frame_count"], item["confidence"]), reverse=True)
    return merged


def draw_door_detections(image_rgb: np.ndarray, doors: list[DoorDetection]) -> np.ndarray:
    """Render doorway bounding boxes and confidence labels onto an RGB image."""
    canvas = image_rgb.copy()
    for i, door in enumerate(doors, start=1):
        x1, y1, x2, y2 = (int(v) for v in door.bbox_xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (56, 189, 248), 2)
        label = f"Door {i} ({door.confidence:.0%})"
        cv2.putText(
            canvas,
            label,
            (x1 + 4, max(20, y1 + 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (56, 189, 248),
            2,
            cv2.LINE_AA,
        )
    return canvas
