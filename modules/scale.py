"""Metric scale calibration (ArUco auto-detection & two-point real distance) and unit formatting."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from modules.calibration import CameraIntrinsics
from modules.slam.base import KeyframeData, MapResult

ARUCO_DICTS: dict[str, int] = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
    "DICT_APRILTAG_36H11": cv2.aruco.DICT_APRILTAG_36H11,
}


@dataclass
class ScaleCalibrationResult:
    """Result of estimating metric scale factor from ArUco markers or two-point measurement."""

    success: bool
    scale_factor: float
    method: str
    observations: int = 0
    std_dev: float = 0.0
    detected_marker_ids: list[int] = field(default_factory=list)
    message: str = ""


def format_distance(distance: float, is_calibrated: bool, decimals: int = 2) -> str:
    """Format any UI distance with explicit calibration status per Milestone 3."""
    unit = "metres (calibrated)" if is_calibrated else "relative units (uncalibrated)"
    return f"{float(distance):.{decimals}f} {unit}"


def distance_unit_label(is_calibrated: bool) -> str:
    return "metres (calibrated)" if is_calibrated else "relative units (uncalibrated)"


def calibrate_scale_two_points(
    point_a_xyz: np.ndarray | tuple[float, float, float],
    point_b_xyz: np.ndarray | tuple[float, float, float],
    measured_distance_m: float,
    current_scale: float = 1.0,
) -> ScaleCalibrationResult:
    """Compute metric scale factor from two SLAM map coordinates and a real physical measurement."""
    if measured_distance_m <= 0:
        raise ValueError("Measured distance in metres must be greater than zero.")
    a = np.asarray(point_a_xyz, dtype=np.float64).ravel()
    b = np.asarray(point_b_xyz, dtype=np.float64).ravel()
    if a.size < 2 or b.size < 2:
        raise ValueError("Points must have at least 2 coordinates.")
    n = min(a.size, b.size)
    current_dist = float(np.linalg.norm(b[:n] - a[:n]))
    if current_dist < 1e-6:
        raise ValueError("Selected two points are identical or too close in the map.")
    # Raw SLAM distance = current_dist / current_scale
    raw_slam_dist = current_dist / max(float(current_scale), 1e-9)
    new_scale = float(measured_distance_m) / raw_slam_dist
    return ScaleCalibrationResult(
        success=True,
        scale_factor=new_scale,
        method="two_point_manual",
        observations=1,
        std_dev=0.0,
        message=(
            f"Calibrated scale factor = {new_scale:.4f} from two-point measurement "
            f"({measured_distance_m:.2f} m over {raw_slam_dist:.3f} raw SLAM units)."
        ),
    )


def detect_aruco_scale(
    keyframes: list[KeyframeData],
    intrinsics: CameraIntrinsics,
    marker_size_m: float,
    dict_name: str = "DICT_4X4_50",
    current_scale: float = 1.0,
) -> ScaleCalibrationResult:
    """Detect printed ArUco markers across keyframes and recover metric scale via multi-view triangulation."""
    if marker_size_m <= 0:
        raise ValueError("ArUco marker side length (m) must be greater than zero.")
    dict_id = ARUCO_DICTS.get(dict_name)
    if dict_id is None:
        raise ValueError(f"Unsupported ArUco dictionary '{dict_name}'.")

    dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())

    # Collect per-marker observations: marker_id -> list of (kf, corners_2d_4x2)
    observations: dict[int, list[tuple[KeyframeData, np.ndarray]]] = {}
    for kf in keyframes:
        bgr = cv2.imread(kf.image_path, cv2.IMREAD_GRAYSCALE)
        if bgr is None:
            continue
        corners_list, ids, _ = detector.detectMarkers(bgr)
        if ids is None or not corners_list:
            continue
        for marker_corners, marker_id in zip(corners_list, ids.ravel()):
            observations.setdefault(int(marker_id), []).append((kf, marker_corners.reshape(4, 2).astype(np.float64)))

    if not observations:
        return ScaleCalibrationResult(
            success=False,
            scale_factor=current_scale,
            method="aruco",
            message=f"No {dict_name} ArUco markers detected in the {len(keyframes)} map keyframes.",
        )

    scale_estimates: list[float] = []
    detected_ids = sorted(observations.keys())

    # 1) Multi-view triangulation of marker corners when seen in >= 2 keyframes
    for _marker_id, obs_list in observations.items():
        if len(obs_list) < 2:
            continue
        for idx_a in range(len(obs_list) - 1):
            kf_a, c_a = obs_list[idx_a]
            eff_a = intrinsics.scaled(kf_a.width, kf_a.height)
            K_a = eff_a.camera_matrix()
            P_a = K_a @ np.hstack([kf_a.rotation_cw, kf_a.translation_cw.reshape(3, 1)])

            for idx_b in range(idx_a + 1, min(len(obs_list), idx_a + 5)):
                kf_b, c_b = obs_list[idx_b]
                baseline = float(np.linalg.norm(kf_b.position_xyz - kf_a.position_xyz))
                if baseline < 1e-3:
                    continue
                eff_b = intrinsics.scaled(kf_b.width, kf_b.height)
                K_b = eff_b.camera_matrix()
                P_b = K_b @ np.hstack([kf_b.rotation_cw, kf_b.translation_cw.reshape(3, 1)])

                pts4d = cv2.triangulatePoints(P_a, P_b, c_a.T, c_b.T)
                w = pts4d[3, :]
                if np.any(np.abs(w) < 1e-7):
                    continue
                pts3d = (pts4d[:3, :] / w).T  # (4, 3) in current map units
                sides = [float(np.linalg.norm(pts3d[(k + 1) % 4] - pts3d[k])) for k in range(4)]
                mean_side = float(np.mean(sides))
                if mean_side > 1e-5 and np.std(sides) / mean_side < 0.35:
                    raw_side = mean_side / max(current_scale, 1e-9)
                    scale_estimates.append(float(marker_size_m) / raw_side)

    if not scale_estimates:
        return ScaleCalibrationResult(
            success=False,
            scale_factor=current_scale,
            method="aruco",
            observations=sum(len(v) for v in observations.values()),
            detected_marker_ids=detected_ids,
            message=(
                f"Detected ArUco marker(s) {detected_ids}, but need at least 2 distinct viewpoints "
                "with parallax to triangulate metric scale. Use two-point manual calibration instead."
            ),
        )

    arr = np.asarray(scale_estimates, dtype=np.float64)
    med_val = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med_val)))
    if mad > 1e-6:
        inliers = arr[np.abs(arr - med_val) <= 2.5 * mad]
        if inliers.size > 0:
            arr = inliers
    final_scale = float(np.median(arr))
    std_dev = float(np.std(arr))
    return ScaleCalibrationResult(
        success=True,
        scale_factor=final_scale,
        method="aruco",
        observations=int(arr.size),
        std_dev=std_dev,
        detected_marker_ids=detected_ids,
        message=(
            f"Auto-calibrated scale = {final_scale:.4f} (std {std_dev:.4f}) from ArUco marker(s) "
            f"{detected_ids} across {int(arr.size)} triangulated pair(s)."
        ),
    )


def apply_scale_to_map(
    map_result: MapResult,
    new_scale_factor: float,
    is_calibrated: bool = True,
) -> MapResult:
    """Idempotently rescale all 3D geometry, poses, and occupancy grid in a MapResult."""
    if new_scale_factor <= 0:
        raise ValueError("scale_factor must be greater than zero.")
    ratio = float(new_scale_factor) / max(float(map_result.scale_factor), 1e-9)

    if map_result.point_cloud.xyz.size > 0:
        map_result.point_cloud.xyz = map_result.point_cloud.xyz * ratio
    for kf in map_result.keyframes:
        kf.position_xyz = kf.position_xyz * ratio
        kf.translation_cw = kf.translation_cw * ratio
    if map_result.occupancy_grid is not None:
        ox, oy = map_result.occupancy_grid["origin_xy"]
        map_result.occupancy_grid["origin_xy"] = (float(ox * ratio), float(oy * ratio))
        map_result.occupancy_grid["resolution_m"] = float(map_result.occupancy_grid["resolution_m"] * ratio)

    map_result.scale_factor = float(new_scale_factor)
    map_result.is_scale_calibrated = bool(is_calibrated)
    return map_result


def evaluate_scale_error(
    point_a_xyz: np.ndarray | tuple[float, float, float],
    point_b_xyz: np.ndarray | tuple[float, float, float],
    independent_measured_m: float,
) -> dict[str, float]:
    """Compare a calibrated map distance against an independently measured ground-truth distance."""
    if independent_measured_m <= 0:
        raise ValueError("Independent measured distance must be greater than zero.")
    a = np.asarray(point_a_xyz, dtype=np.float64).ravel()
    b = np.asarray(point_b_xyz, dtype=np.float64).ravel()
    n = min(a.size, b.size)
    estimated_m = float(np.linalg.norm(b[:n] - a[:n]))
    abs_err = abs(estimated_m - float(independent_measured_m))
    pct_err = (abs_err / float(independent_measured_m)) * 100.0
    return {
        "measured_m": round(float(independent_measured_m), 4),
        "estimated_m": round(estimated_m, 4),
        "abs_error_m": round(abs_err, 4),
        "pct_error": round(pct_err, 2),
    }
