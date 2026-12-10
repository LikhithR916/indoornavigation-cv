"""Modular image-based indoor localization pipeline using ORB feature matching."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from config import CONFIG


@dataclass
class LocalizationConfig:
    """Configurable thresholds for visual quality checks and ORB matching."""

    max_features: int = CONFIG.orb_max_features
    max_image_dim: int = CONFIG.orb_max_image_dim
    lowe_ratio: float = CONFIG.lowe_ratio
    min_good_matches: int = CONFIG.min_good_matches
    confidence_threshold: float = CONFIG.localization_confidence_threshold
    min_margin_over_second: float = CONFIG.min_margin_over_second
    min_blur_variance: float = CONFIG.min_blur_variance
    min_brightness: float = CONFIG.min_brightness
    max_brightness: float = CONFIG.max_brightness
    min_contrast_std: float = CONFIG.min_contrast_std
    use_clahe: bool = True


@dataclass
class ImageQualityReport:
    """Diagnostics for blur, lighting, and contrast of an input image."""

    blur_score: float
    brightness: float
    contrast: float
    quality_score: float
    warnings: list[str] = field(default_factory=list)
    is_usable: bool = True


@dataclass
class FeatureBundle:
    """Extracted keypoints and binary descriptors for a single image."""

    keypoints_xy: np.ndarray
    descriptors: np.ndarray | None
    keypoint_count: int
    quality: ImageQualityReport
    width: int
    height: int


def _resize_for_features(image_rgb: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_dim or max_dim <= 0:
        return image_rgb
    scale = max_dim / float(longest)
    new_w = max(16, int(round(w * scale)))
    new_h = max(16, int(round(h * scale)))
    return cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def assess_image_quality(
    image_rgb: np.ndarray,
    config: LocalizationConfig | None = None,
) -> ImageQualityReport:
    """Evaluate blur, brightness, and contrast without throwing on poor inputs."""
    cfg = config or LocalizationConfig()
    if image_rgb is None or not isinstance(image_rgb, np.ndarray) or image_rgb.ndim < 2:
        return ImageQualityReport(0.0, 0.0, 0.0, 0.0, ["Invalid or empty image array."], is_usable=False)
    if image_rgb.shape[0] < 16 or image_rgb.shape[1] < 16:
        return ImageQualityReport(0.0, 0.0, 0.0, 0.0, ["Image resolution is too small (<16px)."], is_usable=False)

    resized = _resize_for_features(image_rgb, cfg.max_image_dim)
    if resized.ndim == 3:
        gray = cv2.cvtColor(resized.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = resized.astype(np.uint8)

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    warnings: list[str] = []
    if blur_score < cfg.min_blur_variance:
        warnings.append(
            f"Low sharpness / blurry image (Laplacian variance {blur_score:.1f} < {cfg.min_blur_variance:.0f})."
        )
    if brightness < cfg.min_brightness:
        warnings.append(f"Poor lighting / very dark image (brightness {brightness:.1f} < {cfg.min_brightness:.0f}).")
    elif brightness > cfg.max_brightness:
        warnings.append(f"Overexposed / washed-out image (brightness {brightness:.1f} > {cfg.max_brightness:.0f}).")
    if contrast < cfg.min_contrast_std:
        warnings.append(f"Very low visual contrast (std {contrast:.1f} < {cfg.min_contrast_std:.0f}).")

    blur_factor = min(1.0, blur_score / max(cfg.min_blur_variance * 4.0, 1.0))
    contrast_factor = min(1.0, contrast / max(cfg.min_contrast_std * 3.5, 1.0))
    if cfg.min_brightness <= brightness <= cfg.max_brightness:
        light_factor = 1.0
    elif brightness < cfg.min_brightness:
        light_factor = max(0.0, brightness / max(cfg.min_brightness, 1.0))
    else:
        light_factor = max(0.0, (255.0 - brightness) / max(255.0 - cfg.max_brightness, 1.0))

    quality_score = float(np.clip(0.45 * blur_factor + 0.35 * contrast_factor + 0.20 * light_factor, 0.0, 1.0))
    is_usable = contrast >= 3.0 and blur_score >= 2.0
    return ImageQualityReport(
        blur_score=blur_score,
        brightness=brightness,
        contrast=contrast,
        quality_score=quality_score,
        warnings=warnings,
        is_usable=is_usable,
    )


class BaseVisualLocalizer(ABC):
    """Abstract interface for visual indoor localization backends."""

    @abstractmethod
    def extract_features(self, image_rgb: np.ndarray) -> FeatureBundle:
        """Extract visual features from an RGB image."""

    @abstractmethod
    def localize(
        self,
        query_image_rgb: np.ndarray,
        references: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Match a query image against registered location references."""


class ORBVisualLocalizer(BaseVisualLocalizer):
    """ORB + Lowe ratio test + RANSAC geometric verification localizer."""

    def __init__(self, config: LocalizationConfig | None = None) -> None:
        self.config = config or LocalizationConfig()
        self._orb = cv2.ORB_create(  # type: ignore[attr-defined]
            nfeatures=int(self.config.max_features),
            scaleFactor=1.2,
            nlevels=8,
        )
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def _preprocess_gray(self, image_rgb: np.ndarray) -> np.ndarray:
        resized = _resize_for_features(image_rgb, self.config.max_image_dim)
        if resized.ndim == 3:
            gray = cv2.cvtColor(resized.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = resized.astype(np.uint8)
        if self.config.use_clahe:
            gray = self._clahe.apply(gray)
        return gray

    def extract_features(self, image_rgb: np.ndarray) -> FeatureBundle:
        quality = assess_image_quality(image_rgb, self.config)
        if (
            image_rgb is None
            or not isinstance(image_rgb, np.ndarray)
            or image_rgb.ndim < 2
            or min(image_rgb.shape[:2]) < 16
        ):
            return FeatureBundle(
                keypoints_xy=np.empty((0, 2), dtype=np.float32),
                descriptors=None,
                keypoint_count=0,
                quality=quality,
                width=0,
                height=0,
            )

        gray = self._preprocess_gray(image_rgb)
        h, w = gray.shape[:2]
        keypoints, descriptors = self._orb.detectAndCompute(gray, None)
        if not keypoints or descriptors is None or len(keypoints) == 0:
            return FeatureBundle(
                keypoints_xy=np.empty((0, 2), dtype=np.float32),
                descriptors=None,
                keypoint_count=0,
                quality=quality,
                width=w,
                height=h,
            )
        pts = np.array([kp.pt for kp in keypoints], dtype=np.float32)
        return FeatureBundle(
            keypoints_xy=pts,
            descriptors=descriptors,
            keypoint_count=len(keypoints),
            quality=quality,
            width=w,
            height=h,
        )

    def match_descriptors(
        self,
        query_bundle: FeatureBundle,
        ref_descriptors: np.ndarray | None,
        ref_keypoints_xy: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Score a single reference image against the query feature bundle."""
        q_desc = query_bundle.descriptors
        if q_desc is None or ref_descriptors is None or len(q_desc) < 2 or len(ref_descriptors) < 2:
            return {
                "good_matches": 0,
                "inliers": 0,
                "mean_distance": 256.0,
                "match_ratio": 0.0,
                "confidence": 0.0,
                "matched_pairs": [],
            }

        raw_matches = self._matcher.knnMatch(q_desc, ref_descriptors, k=2)
        good = []
        for pair in raw_matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < self.config.lowe_ratio * n.distance:
                    good.append(m)

        good.sort(key=lambda m: m.distance)
        good_count = len(good)
        if good_count == 0:
            return {
                "good_matches": 0,
                "inliers": 0,
                "mean_distance": 256.0,
                "match_ratio": 0.0,
                "confidence": 0.0,
                "matched_pairs": [],
            }

        mean_dist = float(np.mean([m.distance for m in good]))
        denom = max(1, min(len(q_desc), len(ref_descriptors)))
        match_ratio = float(good_count / denom)

        inliers = 0
        has_homography = False
        if (
            good_count >= 8
            and ref_keypoints_xy is not None
            and len(ref_keypoints_xy) >= len(ref_descriptors)
            and len(query_bundle.keypoints_xy) >= len(q_desc)
        ):
            src_pts = np.array([query_bundle.keypoints_xy[m.queryIdx] for m in good], dtype=np.float32).reshape(
                -1, 1, 2
            )
            dst_pts = np.array([ref_keypoints_xy[m.trainIdx] for m in good], dtype=np.float32).reshape(-1, 1, 2)
            homography, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            if homography is not None and mask is not None:
                inliers = int(mask.ravel().sum())
                has_homography = True

        match_count_score = min(1.0, good_count / max(30.0, self.config.min_good_matches * 2.5))
        ratio_score = min(1.0, match_ratio / 0.25)
        descriptor_sim = max(0.0, min(1.0, 1.0 - (mean_dist / 80.0)))
        if has_homography:
            inlier_score = min(1.0, inliers / max(12.0, float(self.config.min_good_matches)))
        else:
            inlier_score = 0.4 * match_count_score

        confidence = float(
            np.clip(
                0.40 * match_count_score + 0.25 * ratio_score + 0.20 * descriptor_sim + 0.15 * inlier_score,
                0.0,
                1.0,
            )
        )
        matched_pairs = [(int(m.queryIdx), int(m.trainIdx), float(m.distance)) for m in good[:60]]
        return {
            "good_matches": good_count,
            "inliers": inliers,
            "mean_distance": round(mean_dist, 2),
            "match_ratio": round(match_ratio, 4),
            "confidence": round(confidence, 4),
            "matched_pairs": matched_pairs,
        }

    def localize(
        self,
        query_image_rgb: np.ndarray,
        references: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Identify the most likely location from reference records or reject if uncertain.

        Each item in `references` should provide:
          - location_id, location_name, floor (optional)
          - image_id, angle_label, file_path
          - descriptors (optional np.ndarray), keypoints_xy (optional np.ndarray), or image_rgb (optional np.ndarray)
        """
        bundle = self.extract_features(query_image_rgb)
        quality_payload = {
            "blur_score": round(bundle.quality.blur_score, 2),
            "brightness": round(bundle.quality.brightness, 2),
            "contrast": round(bundle.quality.contrast, 2),
            "quality_score": round(bundle.quality.quality_score, 3),
            "warnings": list(bundle.quality.warnings),
            "is_usable": bundle.quality.is_usable,
            "query_keypoints": bundle.keypoint_count,
        }

        if not references:
            return {
                "localized": False,
                "status": "No reference images",
                "reason": "No reference images are registered for this environment.",
                "location_id": None,
                "location_name": None,
                "confidence": 0.0,
                "good_matches": 0,
                "inliers": 0,
                "best_image_id": None,
                "best_angle_label": None,
                "best_file_path": None,
                "best_matched_pairs": [],
                "query_keypoints_xy": bundle.keypoints_xy,
                "best_ref_keypoints_xy": None,
                "candidates": [],
                "quality": quality_payload,
            }

        if not bundle.quality.is_usable or bundle.descriptors is None or bundle.keypoint_count < 4:
            reason = (
                " ".join(bundle.quality.warnings)
                if bundle.quality.warnings
                else f"Insufficient visual features detected ({bundle.keypoint_count} keypoints)."
            )
            return {
                "localized": False,
                "status": "Low image quality / insufficient features",
                "reason": reason,
                "location_id": None,
                "location_name": None,
                "confidence": 0.0,
                "good_matches": 0,
                "inliers": 0,
                "best_image_id": None,
                "best_angle_label": None,
                "best_file_path": None,
                "best_matched_pairs": [],
                "query_keypoints_xy": bundle.keypoints_xy,
                "best_ref_keypoints_xy": None,
                "candidates": [],
                "quality": quality_payload,
            }

        per_location: dict[str, dict[str, Any]] = {}
        for ref in references:
            ref_desc = ref.get("descriptors")
            ref_pts = ref.get("keypoints_xy")
            if ref_desc is None and ref.get("image_rgb") is not None:
                ref_bundle = self.extract_features(ref["image_rgb"])
                ref_desc = ref_bundle.descriptors
                ref_pts = ref_bundle.keypoints_xy
            if ref_desc is None:
                continue

            score = self.match_descriptors(bundle, ref_desc, ref_pts)
            loc_id = str(ref["location_id"])
            entry = {
                "location_id": loc_id,
                "location_name": str(ref.get("location_name", loc_id)),
                "floor": str(ref.get("floor", "Ground")),
                "image_id": ref.get("image_id"),
                "angle_label": str(ref.get("angle_label", "Front")),
                "file_path": ref.get("file_path"),
                "ref_keypoints_xy": ref_pts,
                **score,
            }

            existing = per_location.get(loc_id)
            if existing is None:
                entry["supporting_angles"] = 1 if score["good_matches"] >= self.config.min_good_matches else 0
                per_location[loc_id] = entry
            else:
                if score["good_matches"] >= self.config.min_good_matches:
                    existing["supporting_angles"] += 1
                if (entry["confidence"], entry["good_matches"], entry["inliers"]) > (
                    existing["confidence"],
                    existing["good_matches"],
                    existing["inliers"],
                ):
                    supporting = existing["supporting_angles"]
                    entry["supporting_angles"] = supporting
                    per_location[loc_id] = entry

        if not per_location:
            return {
                "localized": False,
                "status": "No usable reference features",
                "reason": "Registered reference images have missing files or unreadable features.",
                "location_id": None,
                "location_name": None,
                "confidence": 0.0,
                "good_matches": 0,
                "inliers": 0,
                "best_image_id": None,
                "best_angle_label": None,
                "best_file_path": None,
                "best_matched_pairs": [],
                "query_keypoints_xy": bundle.keypoints_xy,
                "best_ref_keypoints_xy": None,
                "candidates": [],
                "quality": quality_payload,
            }

        # Multi-angle corroboration bonus when >=2 distinct angles of same location match well
        for loc_entry in per_location.values():
            if loc_entry["supporting_angles"] >= 2:
                bonus = min(0.08, 0.04 * (loc_entry["supporting_angles"] - 1))
                loc_entry["confidence"] = round(min(1.0, loc_entry["confidence"] + bonus), 4)

        ranked = sorted(
            per_location.values(),
            key=lambda item: (item["confidence"], item["inliers"], item["good_matches"]),
            reverse=True,
        )
        best = ranked[0]
        second = ranked[1] if len(ranked) > 1 else None

        candidates_summary = [
            {
                "location_id": item["location_id"],
                "location_name": item["location_name"],
                "floor": item["floor"],
                "angle_label": item["angle_label"],
                "confidence": item["confidence"],
                "good_matches": item["good_matches"],
                "inliers": item["inliers"],
                "mean_distance": item["mean_distance"],
            }
            for item in ranked[:5]
        ]

        # Strict acceptance criteria to avoid false location claims
        rejection_reasons: list[str] = []
        if best["good_matches"] < self.config.min_good_matches:
            rejection_reasons.append(
                f"Too few visual matches ({best['good_matches']} < {self.config.min_good_matches} required)."
            )
        if best["confidence"] < self.config.confidence_threshold:
            rejection_reasons.append(
                f"Match confidence too low ({best['confidence']:.1%} < {self.config.confidence_threshold:.0%} threshold)."
            )
        if (
            second is not None
            and second["confidence"] >= self.config.confidence_threshold * 0.75
            and (best["confidence"] - second["confidence"]) < self.config.min_margin_over_second
        ):
            rejection_reasons.append(
                f"Ambiguous visual match between '{best['location_name']}' ({best['confidence']:.1%}) "
                f"and '{second['location_name']}' ({second['confidence']:.1%})."
            )

        if rejection_reasons:
            if bundle.quality.warnings:
                rejection_reasons.extend(bundle.quality.warnings)
            return {
                "localized": False,
                "status": "Unknown location (insufficient confidence)",
                "reason": " ".join(rejection_reasons),
                "location_id": None,
                "location_name": None,
                "confidence": best["confidence"],
                "good_matches": best["good_matches"],
                "inliers": best["inliers"],
                "best_image_id": best["image_id"],
                "best_angle_label": best["angle_label"],
                "best_file_path": best["file_path"],
                "best_matched_pairs": best["matched_pairs"],
                "query_keypoints_xy": bundle.keypoints_xy,
                "best_ref_keypoints_xy": best["ref_keypoints_xy"],
                "candidates": candidates_summary,
                "quality": quality_payload,
            }

        return {
            "localized": True,
            "status": "Localized",
            "reason": (
                f"Matched '{best['location_name']}' ({best['angle_label']} view) "
                f"with {best['good_matches']} good ORB matches and {best['inliers']} geometric inliers."
            ),
            "location_id": best["location_id"],
            "location_name": best["location_name"],
            "confidence": best["confidence"],
            "good_matches": best["good_matches"],
            "inliers": best["inliers"],
            "best_image_id": best["image_id"],
            "best_angle_label": best["angle_label"],
            "best_file_path": best["file_path"],
            "best_matched_pairs": best["matched_pairs"],
            "query_keypoints_xy": bundle.keypoints_xy,
            "best_ref_keypoints_xy": best["ref_keypoints_xy"],
            "candidates": candidates_summary,
            "quality": quality_payload,
        }


def build_reference_records(
    storage, environment_id: str, localizer: BaseVisualLocalizer | None = None
) -> list[dict[str, Any]]:
    """Load all reference images and cached/recomputed ORB descriptors for an environment."""
    loc_by_id = {loc["location_id"]: loc for loc in storage.list_locations(environment_id)}
    images = storage.list_reference_images(environment_id=environment_id)
    orb_localizer = localizer or ORBVisualLocalizer()
    records: list[dict[str, Any]] = []

    for img in images:
        loc = loc_by_id.get(img["location_id"])
        if loc is None:
            continue
        descriptors, keypoints_xy = storage.load_cached_features(img.get("descriptor_path", ""))
        if descriptors is None:
            rgb = storage.load_image_rgb(img["file_path"])
            if rgb is None:
                continue
            bundle = orb_localizer.extract_features(rgb)
            descriptors = bundle.descriptors
            keypoints_xy = bundle.keypoints_xy
            if descriptors is not None:
                storage.update_reference_image_features(
                    img["image_id"],
                    quality_score=bundle.quality.quality_score,
                    keypoint_count=bundle.keypoint_count,
                    descriptors=descriptors,
                    keypoints_xy=keypoints_xy,
                )
        if descriptors is None:
            continue
        records.append(
            {
                "image_id": img["image_id"],
                "location_id": loc["location_id"],
                "location_name": loc["name"],
                "floor": loc["floor"],
                "angle_label": img["angle_label"],
                "file_path": img["file_path"],
                "descriptors": descriptors,
                "keypoints_xy": keypoints_xy,
            }
        )
    return records
