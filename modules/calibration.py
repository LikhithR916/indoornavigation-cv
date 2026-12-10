"""Camera intrinsic calibration via OpenCV checkerboard and documented fallback estimation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class CameraIntrinsics:
    """Pinhole + radial/tangential distortion intrinsics for a camera/phone."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    reprojection_error: float | None = None
    is_calibrated: bool = False
    camera_id: str = ""
    name: str = "Fallback Estimate"
    warning: str = ""

    def camera_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def dist_array(self) -> np.ndarray:
        coeffs = list(self.dist_coeffs)
        while len(coeffs) < 5:
            coeffs.append(0.0)
        return np.array(coeffs[:5], dtype=np.float64)

    def scaled(self, new_width: int, new_height: int) -> "CameraIntrinsics":
        """Return intrinsics scaled to a resized frame resolution."""
        if self.width <= 0 or self.height <= 0 or (new_width == self.width and new_height == self.height):
            return self
        sx = float(new_width) / float(self.width)
        sy = float(new_height) / float(self.height)
        return CameraIntrinsics(
            width=int(new_width),
            height=int(new_height),
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            dist_coeffs=list(self.dist_coeffs),
            reprojection_error=self.reprojection_error,
            is_calibrated=self.is_calibrated,
            camera_id=self.camera_id,
            name=self.name,
            warning=self.warning,
        )

    def to_colmap_params(self) -> tuple[str, str]:
        """Return (camera_model, comma-separated camera_params) for pycolmap."""
        d = self.dist_array()
        if any(abs(v) > 1e-7 for v in d[:4]):
            return (
                "OPENCV",
                f"{self.fx:.6f},{self.fy:.6f},{self.cx:.6f},{self.cy:.6f},{d[0]:.6f},{d[1]:.6f},{d[2]:.6f},{d[3]:.6f}",
            )
        return "PINHOLE", f"{self.fx:.6f},{self.fy:.6f},{self.cx:.6f},{self.cy:.6f}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "name": self.name,
            "width": int(self.width),
            "height": int(self.height),
            "fx": float(self.fx),
            "fy": float(self.fy),
            "cx": float(self.cx),
            "cy": float(self.cy),
            "dist_coeffs": [float(v) for v in self.dist_coeffs],
            "reprojection_error": float(self.reprojection_error) if self.reprojection_error is not None else None,
            "is_calibrated": bool(self.is_calibrated),
            "warning": self.warning,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CameraIntrinsics":
        return cls(
            camera_id=str(data.get("camera_id", "")),
            name=str(data.get("name", "Camera")),
            width=int(data["width"]),
            height=int(data["height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            dist_coeffs=[float(v) for v in data.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0, 0.0])],
            reprojection_error=(
                float(data["reprojection_error"]) if data.get("reprojection_error") is not None else None
            ),
            is_calibrated=bool(data.get("is_calibrated", False)),
            warning=str(data.get("warning", "")),
        )


@dataclass
class CalibrationResult:
    """Output of a checkerboard camera calibration run."""

    success: bool
    intrinsics: CameraIntrinsics | None
    frames_evaluated: int
    frames_used: int
    reprojection_error: float | None
    message: str
    preview_rgb: np.ndarray | None = None


def estimate_fallback_intrinsics(
    width: int,
    height: int,
    hfov_deg: float = 65.0,
    name: str = "Uncalibrated Fallback Camera",
) -> CameraIntrinsics:
    """Documented pinhole approximation when no checkerboard calibration is available.

    Uses f = (width / 2) / tan(hfov / 2) with zero distortion. Accuracy drops
    on wide-angle phone lenses, causing radial drift and PnP pose errors.
    """
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive.")
    clamped_fov = min(130.0, max(30.0, float(hfov_deg)))
    focal = (float(width) * 0.5) / math.tan(math.radians(clamped_fov) * 0.5)
    return CameraIntrinsics(
        width=int(width),
        height=int(height),
        fx=focal,
        fy=focal,
        cx=float(width) * 0.5,
        cy=float(height) * 0.5,
        dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
        reprojection_error=None,
        is_calibrated=False,
        name=name,
        warning=(
            f"Using uncalibrated pinhole fallback (HFOV={clamped_fov:.0f} deg, zero distortion). "
            "Pose, point cloud, and scale accuracy may degrade; run checkerboard calibration for best results."
        ),
    )


def calibrate_from_checkerboard_images(
    images_rgb: list[np.ndarray],
    board_size: tuple[int, int] = (9, 6),
    square_size_m: float = 0.025,
    camera_name: str = "Calibrated Camera",
) -> CalibrationResult:
    """Calibrate camera intrinsics from RGB images of an inner-corner checkerboard."""
    cols, rows = int(board_size[0]), int(board_size[1])
    if cols < 3 or rows < 3:
        raise ValueError("Checkerboard inner corner grid must be at least 3x3.")
    if square_size_m <= 0:
        raise ValueError("Checkerboard square size must be positive.")
    if not images_rgb:
        return CalibrationResult(False, None, 0, 0, None, "No calibration images provided.")

    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_m)

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    target_size: tuple[int, int] | None = None
    preview_rgb: np.ndarray | None = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)

    for rgb in images_rgb:
        if rgb is None or rgb.ndim < 2:
            continue
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        if target_size is None:
            target_size = (w, h)
        elif (w, h) != target_size:
            continue
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
        found, corners = cv2.findChessboardCorners(
            np.asarray(gray, dtype=np.uint8),
            (cols, rows),
            None,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK,
        )
        if not found:
            continue
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(objp)
        img_points.append(refined)
        if preview_rgb is None:
            vis = rgb.copy()
            cv2.drawChessboardCorners(vis, (cols, rows), refined, found)
            preview_rgb = vis

    if len(img_points) < 3 or target_size is None:
        return CalibrationResult(
            success=False,
            intrinsics=None,
            frames_evaluated=len(images_rgb),
            frames_used=len(img_points),
            reprojection_error=None,
            message=(
                f"Detected checkerboard in only {len(img_points)}/{len(images_rgb)} image(s); "
                "at least 3 varied angles are required (8-15 recommended)."
            ),
            preview_rgb=preview_rgb,
        )

    rms, mtx, dist, _, _ = cv2.calibrateCamera(obj_points, img_points, target_size, None, None)
    w, h = target_size
    intrinsics = CameraIntrinsics(
        width=w,
        height=h,
        fx=float(mtx[0, 0]),
        fy=float(mtx[1, 1]),
        cx=float(mtx[0, 2]),
        cy=float(mtx[1, 2]),
        dist_coeffs=[float(v) for v in dist.ravel()[:5]],
        reprojection_error=float(rms),
        is_calibrated=True,
        name=camera_name.strip() or "Calibrated Camera",
    )
    return CalibrationResult(
        success=True,
        intrinsics=intrinsics,
        frames_evaluated=len(images_rgb),
        frames_used=len(img_points),
        reprojection_error=float(rms),
        message=f"Calibrated '{intrinsics.name}' using {len(img_points)} frame(s) (RMS reprojection error: {rms:.3f} px).",
        preview_rgb=preview_rgb,
    )


def calibrate_from_video(
    video_path: str | Path,
    board_size: tuple[int, int] = (9, 6),
    square_size_m: float = 0.025,
    max_frames: int = 30,
    camera_name: str = "Calibrated Video Camera",
) -> CalibrationResult:
    """Sample evenly spaced frames from a calibration video and run checkerboard calibration."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return CalibrationResult(False, None, 0, 0, None, f"Could not open calibration video: {video_path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            return CalibrationResult(False, None, 0, 0, None, "Calibration video has no readable frames.")
        indices = np.unique(np.linspace(0, total - 1, min(max_frames, total), dtype=int))
        frames: list[np.ndarray] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return calibrate_from_checkerboard_images(
            frames,
            board_size=board_size,
            square_size_m=square_size_m,
            camera_name=camera_name,
        )
    finally:
        cap.release()
