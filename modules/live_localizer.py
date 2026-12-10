"""Live 6-DoF camera localization with ORB+PnP, OCR cue fusion, rejection, and temporal smoothing."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Sequence

import cv2
import numpy as np

from modules.calibration import CameraIntrinsics
from modules.indoor_map import IndoorMap
from modules.localization import assess_image_quality
from modules.ocr import BaseOCRBackend, matches_room_patterns, normalize_sign_text
from modules.qr_anchor import detect_qr_anchor
from modules.slam.base import BaseMapper, MapResult, PoseResult
from modules.slam.registry import get_mapper


@dataclass
class LiveLocalizationConfig:
    """Configuration for live 6-DoF localization and temporal smoothing."""

    min_confidence: float = 0.35
    min_inliers: int = 10
    use_ocr_cue: bool = True
    ocr_fallback_only: bool = True
    use_qr_cue: bool = True
    max_query_dim: int = 720
    ocr_boost: float = 0.14
    ema_alpha: float = 0.55
    max_single_frame_jump_m: float = 4.5
    hysteresis_frames: int = 2


class TemporalPoseFilter:
    """Confidence-weighted EMA and hysteresis filter preventing single-frame pose jumps."""

    def __init__(self, config: LiveLocalizationConfig | None = None) -> None:
        self.config = config or LiveLocalizationConfig()
        self.last_position: np.ndarray | None = None
        self.last_heading_deg: float | None = None
        self.stable_node_id: str | None = None
        self._pending_node_id: str | None = None
        self._pending_count: int = 0

    def reset(self) -> None:
        self.last_position = None
        self.last_heading_deg = None
        self.stable_node_id = None
        self._pending_node_id = None
        self._pending_count = 0

    @staticmethod
    def _blend_angle_deg(prev_deg: float, curr_deg: float, alpha: float) -> float:
        p = math.radians(prev_deg)
        c = math.radians(curr_deg)
        x = (1.0 - alpha) * math.cos(p) + alpha * math.cos(c)
        y = (1.0 - alpha) * math.sin(p) + alpha * math.sin(c)
        return float(math.degrees(math.atan2(y, x)))

    def update(self, raw: PoseResult, is_calibrated: bool = True) -> PoseResult:
        if not raw.localized or raw.position_xyz is None:
            return raw

        pos = np.asarray(raw.position_xyz, dtype=np.float64)
        heading = float(raw.heading_deg or 0.0)
        cand_node = raw.nearest_node_id

        if self.last_position is not None and is_calibrated:
            jump = float(np.linalg.norm(pos[:2] - self.last_position[:2]))
            if jump > self.config.max_single_frame_jump_m and raw.confidence < 0.72:
                # Require consecutive corroboration before jumping across distant corridor segments
                if cand_node == self._pending_node_id:
                    self._pending_count += 1
                else:
                    self._pending_node_id = cand_node
                    self._pending_count = 1
                if self._pending_count < self.config.hysteresis_frames:
                    return PoseResult(
                        localized=True,
                        position_xyz=self.last_position.copy(),
                        heading_deg=self.last_heading_deg,
                        confidence=raw.confidence,
                        inliers=raw.inliers,
                        good_matches=raw.good_matches,
                        matched_keyframe_id=raw.matched_keyframe_id,
                        nearest_node_id=self.stable_node_id or cand_node,
                        reason=raw.reason + " (held by temporal jump hysteresis)",
                        candidates=raw.candidates,
                        reprojection_error_px=raw.reprojection_error_px,
                    )

        alpha = float(np.clip(self.config.ema_alpha * max(0.35, raw.confidence), 0.15, 0.85))
        if self.last_position is not None:
            smoothed_pos = (1.0 - alpha) * self.last_position + alpha * pos
        else:
            smoothed_pos = pos
        if self.last_heading_deg is not None:
            smoothed_heading = self._blend_angle_deg(self.last_heading_deg, heading, alpha)
        else:
            smoothed_heading = heading

        # Node hysteresis
        if self.stable_node_id is None:
            self.stable_node_id = cand_node
            self._pending_node_id = None
            self._pending_count = 0
        elif cand_node and cand_node != self.stable_node_id:
            if raw.confidence >= 0.78:
                self.stable_node_id = cand_node
                self._pending_node_id = None
                self._pending_count = 0
            else:
                if cand_node == self._pending_node_id:
                    self._pending_count += 1
                else:
                    self._pending_node_id = cand_node
                    self._pending_count = 1
                if self._pending_count >= self.config.hysteresis_frames:
                    self.stable_node_id = cand_node
                    self._pending_node_id = None
                    self._pending_count = 0

        self.last_position = smoothed_pos
        self.last_heading_deg = smoothed_heading

        return PoseResult(
            localized=True,
            position_xyz=smoothed_pos,
            heading_deg=smoothed_heading,
            confidence=raw.confidence,
            inliers=raw.inliers,
            good_matches=raw.good_matches,
            matched_keyframe_id=raw.matched_keyframe_id,
            nearest_node_id=self.stable_node_id or cand_node,
            reason=raw.reason,
            candidates=raw.candidates,
            reprojection_error_px=raw.reprojection_error_px,
        )


def _nearest_graph_node(
    pos_xyz: np.ndarray,
    indoor_map: IndoorMap | None,
    floor: str | None = None,
) -> str | None:
    if indoor_map is None or not indoor_map.locations:
        return None
    best_id: str | None = None
    best_dist = float("inf")
    for lid, loc in indoor_map.locations.items():
        if floor and loc.get("floor") != floor:
            continue
        if loc.get("x") is None or loc.get("y") is None:
            continue
        d = math.hypot(float(loc["x"]) - float(pos_xyz[0]), float(loc["y"]) - float(pos_xyz[1]))
        if d < best_dist:
            best_dist = d
            best_id = lid
    return best_id


class LiveCameraLocalizer:
    """Combines SLAM/SfM 2D-3D PnP pose, OCR sign cue, quality rejection, and temporal filtering."""

    def __init__(
        self,
        mapper: BaseMapper | None = None,
        ocr_backend: BaseOCRBackend | None = None,
        config: LiveLocalizationConfig | None = None,
    ) -> None:
        self.mapper = mapper or get_mapper("pycolmap")
        self.ocr_backend = ocr_backend
        self.config = config or LiveLocalizationConfig()
        self.pose_filter = TemporalPoseFilter(self.config)

    def localize_frame(
        self,
        frame_rgb: np.ndarray,
        map_result: MapResult,
        indoor_map: IndoorMap | None = None,
        ocr_records: list[dict[str, Any]] | None = None,
        ocr_patterns: Sequence[str] | None = None,
        intrinsics: CameraIntrinsics | None = None,
        floor: str | None = None,
        apply_smoothing: bool = True,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        quality = assess_image_quality(frame_rgb)
        if not quality.is_usable:
            return {
                "localized": False,
                "position_xyz": None,
                "heading_deg": None,
                "nearest_node_id": None,
                "confidence": 0.0,
                "inliers": 0,
                "good_matches": 0,
                "ocr_texts": [],
                "reason": " ".join(quality.warnings) or "Image quality too low for localization.",
                "candidates": [],
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
            }

        # Downscale high-res mobile camera frames cleanly for real-time CPU matching
        h0, w0 = frame_rgb.shape[:2]
        if max(h0, w0) > self.config.max_query_dim:
            scale_q = float(self.config.max_query_dim) / float(max(h0, w0))
            nw, nh = max(64, int(round(w0 * scale_q))), max(64, int(round(h0 * scale_q)))
            frame_rgb = cv2.resize(frame_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            if intrinsics is not None:
                intrinsics = intrinsics.scaled(nw, nh)

        pose = self.mapper.localize(frame_rgb, map_result, intrinsics=intrinsics)

        # Optional OCR room-number cue (skipped on strong PnP hits when ocr_fallback_only=True for 3-5x CPU speedup)
        detected_signs: list[str] = []
        ocr_matched_node: str | None = None
        strong_pnp_hit = pose.localized and pose.confidence >= 0.72 and pose.inliers >= 22
        run_live_ocr = (
            self.config.use_ocr_cue
            and self.ocr_backend is not None
            and ((not self.config.ocr_fallback_only) or (not strong_pnp_hit))
        )
        if run_live_ocr and self.ocr_backend is not None:
            try:
                boxes = self.ocr_backend.detect(frame_rgb)
                for b in boxes:
                    if b.confidence >= 0.40 and matches_room_patterns(b.normalized_text, ocr_patterns):
                        detected_signs.append(b.normalized_text)
            except Exception:
                detected_signs = []

        if detected_signs:
            sign_set = set(detected_signs)
            for rec in ocr_records or []:
                norm = normalize_sign_text(rec.get("normalized_text") or rec.get("text") or "")
                if norm in sign_set and rec.get("nearest_node_id"):
                    ocr_matched_node = str(rec["nearest_node_id"])
                    break
            if ocr_matched_node is None and indoor_map is not None:
                for lid, loc in indoor_map.locations.items():
                    if normalize_sign_text(loc["name"]) in sign_set:
                        ocr_matched_node = lid
                        break

        # Optional QR location-anchor fallback/boost cue
        qr_payload: str | None = None
        qr_matched_node: str | None = None
        if self.config.use_qr_cue and indoor_map is not None:
            qr_det = detect_qr_anchor(frame_rgb)
            if qr_det is not None:
                qr_payload = qr_det.payload
                norm_qr = qr_det.payload.strip().upper()
                start_tok = norm_qr.split("->", 1)[0].strip() if "->" in norm_qr else norm_qr
                for lid, loc in indoor_map.locations.items():
                    loc_qr = str(loc.get("qr_code", "")).strip().upper()
                    loc_name = str(loc.get("name", "")).strip().upper()
                    if (loc_qr and loc_qr in {norm_qr, start_tok}) or loc_name in {norm_qr, start_tok}:
                        qr_matched_node = lid
                        break

        if pose.localized and pose.position_xyz is not None:
            if indoor_map is not None and (
                not pose.nearest_node_id or pose.nearest_node_id not in indoor_map.locations
            ):
                pose.nearest_node_id = _nearest_graph_node(pose.position_xyz, indoor_map, floor=floor)
            if qr_matched_node:
                if pose.nearest_node_id == qr_matched_node:
                    pose.confidence = round(min(1.0, pose.confidence + 0.12), 4)
                    pose.reason += f" Confirmed by QR anchor ({qr_payload})."
                elif pose.confidence < 0.70:
                    pose.nearest_node_id = qr_matched_node
                    pose.confidence = round(min(1.0, pose.confidence + 0.10), 4)
                    pose.reason += f" Node anchored by QR code ({qr_payload})."
            if ocr_matched_node:
                if pose.nearest_node_id == ocr_matched_node:
                    pose.confidence = round(min(1.0, pose.confidence + self.config.ocr_boost), 4)
                    pose.reason += f" Confirmed by live OCR sign ({', '.join(detected_signs)})."
                elif pose.confidence < 0.65:
                    pose.nearest_node_id = ocr_matched_node
                    pose.confidence = round(min(1.0, pose.confidence + self.config.ocr_boost * 0.7), 4)
                    pose.reason += f" Node guided by live OCR sign ({', '.join(detected_signs)})."
        elif qr_matched_node and indoor_map is not None and qr_matched_node in indoor_map.locations:
            loc = indoor_map.locations[qr_matched_node]
            pose = PoseResult(
                localized=True,
                position_xyz=(
                    np.array([float(loc["x"]), float(loc["y"]), float(loc.get("z") or 0.0)])
                    if loc.get("x") is not None and loc.get("y") is not None
                    else None
                ),
                heading_deg=self.pose_filter.last_heading_deg or 0.0,
                confidence=0.90,
                inliers=pose.inliers,
                good_matches=pose.good_matches,
                nearest_node_id=qr_matched_node,
                reason=f"Localized via QR code anchor ({qr_payload}).",
                candidates=pose.candidates,
            )
        elif ocr_matched_node and indoor_map is not None and ocr_matched_node in indoor_map.locations:
            # OCR sign alone can provide coarse topological fallback if geometry failed due to tight framing
            loc = indoor_map.locations[ocr_matched_node]
            if loc.get("x") is not None and loc.get("y") is not None:
                pose = PoseResult(
                    localized=True,
                    position_xyz=np.array([float(loc["x"]), float(loc["y"]), float(loc.get("z") or 0.0)]),
                    heading_deg=self.pose_filter.last_heading_deg or 0.0,
                    confidence=0.42,
                    inliers=pose.inliers,
                    good_matches=pose.good_matches,
                    nearest_node_id=ocr_matched_node,
                    reason=f"Localized via live room signage OCR ({', '.join(detected_signs)}).",
                    candidates=pose.candidates,
                )

        if pose.localized and pose.confidence < self.config.min_confidence:
            pose = PoseResult(
                localized=False,
                position_xyz=None,
                heading_deg=None,
                confidence=pose.confidence,
                inliers=pose.inliers,
                good_matches=pose.good_matches,
                matched_keyframe_id=pose.matched_keyframe_id,
                nearest_node_id=None,
                reason=f"Confidence {pose.confidence:.1%} below {self.config.min_confidence:.0%} threshold.",
                candidates=pose.candidates,
            )

        if apply_smoothing:
            pose = self.pose_filter.update(pose, is_calibrated=map_result.is_scale_calibrated)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "localized": pose.localized,
            "position_xyz": pose.position_xyz.tolist() if pose.position_xyz is not None else None,
            "heading_deg": pose.heading_deg,
            "nearest_node_id": pose.nearest_node_id,
            "matched_keyframe_id": pose.matched_keyframe_id,
            "confidence": pose.confidence,
            "inliers": pose.inliers,
            "good_matches": pose.good_matches,
            "reprojection_error_px": pose.reprojection_error_px,
            "ocr_texts": detected_signs,
            "qr_payload": qr_payload,
            "reason": pose.reason,
            "candidates": pose.candidates,
            "latency_ms": round(elapsed_ms, 1),
        }
