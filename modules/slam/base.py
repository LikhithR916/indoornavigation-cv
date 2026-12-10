"""Abstract SLAM/SfM mapping interface, data structures, and map artifact persistence."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
from typing import Any, Callable

import cv2
import numpy as np

from modules.calibration import CameraIntrinsics

ProgressCallback = Callable[[float, str], None]


@dataclass
class KeyframeData:
    """Reconstructed keyframe with camera pose, ORB descriptors, and 2D-3D bindings."""

    keyframe_id: str
    frame_idx: int
    timestamp_s: float
    image_path: str
    width: int
    height: int
    rotation_cw: np.ndarray  # (3, 3) world-to-camera rotation
    translation_cw: np.ndarray  # (3,) world-to-camera translation
    position_xyz: np.ndarray  # (3,) camera center in world coordinates
    heading_deg: float
    keypoints_xy: np.ndarray  # (K, 2) float32
    descriptors: np.ndarray | None  # (K, 32) uint8
    kp_to_point3d: np.ndarray  # (K,) int32, -1 if unassociated
    node_id: str = ""

    def to_metadata(self) -> dict[str, Any]:
        return {
            "keyframe_id": self.keyframe_id,
            "frame_idx": int(self.frame_idx),
            "timestamp_s": float(self.timestamp_s),
            "image_path": self.image_path,
            "width": int(self.width),
            "height": int(self.height),
            "rotation_cw": self.rotation_cw.tolist(),
            "translation_cw": self.translation_cw.tolist(),
            "position_xyz": self.position_xyz.tolist(),
            "heading_deg": float(self.heading_deg),
            "node_id": self.node_id,
            "orb_kp_count": int(len(self.keypoints_xy)),
            "linked_3d_count": int(np.sum(self.kp_to_point3d >= 0)) if self.kp_to_point3d.size else 0,
        }


@dataclass
class PointCloudData:
    """Sparse 3D map point cloud."""

    xyz: np.ndarray  # (N, 3) float64
    rgb: np.ndarray  # (N, 3) uint8
    errors: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float32))


@dataclass
class TrackingSegment:
    """Contiguous video segment tracking outcome (tracked vs lost)."""

    start_idx: int
    end_idx: int
    start_s: float
    end_s: float
    status: str  # "tracked" or "lost"
    frame_count: int
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_idx": int(self.start_idx),
            "end_idx": int(self.end_idx),
            "start_s": float(self.start_s),
            "end_s": float(self.end_s),
            "status": self.status,
            "frame_count": int(self.frame_count),
            "reason": self.reason,
        }


@dataclass
class MapResult:
    """Complete output of a SLAM/SfM video reconstruction."""

    engine: str
    keyframes: list[KeyframeData]
    point_cloud: PointCloudData
    intrinsics: CameraIntrinsics
    scale_factor: float = 1.0
    is_scale_calibrated: bool = False
    tracking_segments: list[TrackingSegment] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    floor_plane: dict[str, Any] | None = None
    occupancy_grid: dict[str, Any] | None = None


@dataclass
class PoseResult:
    """6-DoF localization result for a query camera frame."""

    localized: bool
    position_xyz: np.ndarray | None
    heading_deg: float | None
    confidence: float
    inliers: int
    good_matches: int
    matched_keyframe_id: str | None = None
    nearest_node_id: str | None = None
    reason: str = ""
    candidates: list[dict[str, Any]] = field(default_factory=list)
    reprojection_error_px: float | None = None


class BaseMapper(ABC):
    """Swappable interface for SLAM / SfM mapping and localization engines."""

    engine_name: str = "base"

    @classmethod
    @abstractmethod
    def is_available(cls) -> tuple[bool, str]:
        """Return (available, human_readable_status)."""

    @abstractmethod
    def build_map(
        self,
        video_path: str | Path,
        work_dir: str | Path,
        intrinsics: CameraIntrinsics | None = None,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        extracted_frames: list[tuple[int, float, np.ndarray]] | None = None,
    ) -> MapResult:
        """Build a 3D map, trajectory, and ORB landmark database from a video."""

    @abstractmethod
    def localize(
        self,
        frame_rgb: np.ndarray,
        map_result: MapResult,
        intrinsics: CameraIntrinsics | None = None,
    ) -> PoseResult:
        """Estimate 6-DoF camera pose inside an existing reconstructed map."""


def save_map_artifacts(map_result: MapResult, output_dir: str | Path) -> dict[str, str]:
    """Persist keyframes, poses, 3D points, ORB descriptors, intrinsics, and scale to disk."""
    out = Path(output_dir)
    kf_dir = out / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)

    pc_path = out / "point_cloud.npz"
    np.savez_compressed(
        pc_path,
        xyz=np.asarray(map_result.point_cloud.xyz, dtype=np.float32),
        rgb=np.asarray(map_result.point_cloud.rgb, dtype=np.uint8),
        errors=np.asarray(map_result.point_cloud.errors, dtype=np.float32),
    )

    traj_xyz = (
        np.array([kf.position_xyz for kf in map_result.keyframes], dtype=np.float32)
        if map_result.keyframes
        else np.empty((0, 3), dtype=np.float32)
    )
    traj_path = out / "trajectory.npz"
    np.savez_compressed(traj_path, positions=traj_xyz)

    orb_index_path = out / "orb_index.npz"
    orb_payload: dict[str, np.ndarray] = {}
    kf_meta: list[dict[str, Any]] = []
    for idx, kf in enumerate(map_result.keyframes):
        dst_img = kf_dir / f"{kf.keyframe_id}.png"
        if kf.image_path:
            src_img = Path(kf.image_path)
            if src_img.is_file() and src_img.resolve() != dst_img.resolve():
                img = cv2.imread(str(src_img), cv2.IMREAD_COLOR)
                if img is not None:
                    cv2.imwrite(str(dst_img), img)
                    kf.image_path = str(dst_img)
        orb_payload[f"kps_{idx}"] = np.asarray(kf.keypoints_xy, dtype=np.float32)
        orb_payload[f"desc_{idx}"] = (
            np.asarray(kf.descriptors, dtype=np.uint8)
            if kf.descriptors is not None
            else np.empty((0, 32), dtype=np.uint8)
        )
        orb_payload[f"pt3d_{idx}"] = np.asarray(kf.kp_to_point3d, dtype=np.int32)
        kf_meta.append(kf.to_metadata())

    np.savez_compressed(str(orb_index_path), **orb_payload)  # type: ignore[arg-type]

    occ_path = ""
    if map_result.occupancy_grid is not None:
        occ_file = out / "occupancy_grid.npz"
        occ_path = str(occ_file)
        np.savez_compressed(
            occ_file,
            grid=np.asarray(map_result.occupancy_grid["grid"], dtype=np.uint8),
            origin_xy=np.asarray(map_result.occupancy_grid["origin_xy"], dtype=np.float32),
            resolution_m=np.array([float(map_result.occupancy_grid["resolution_m"])], dtype=np.float32),
        )

    manifest = {
        "engine": map_result.engine,
        "intrinsics": map_result.intrinsics.to_dict(),
        "scale_factor": float(map_result.scale_factor),
        "is_scale_calibrated": bool(map_result.is_scale_calibrated),
        "keyframes": kf_meta,
        "tracking_segments": [seg.to_dict() for seg in map_result.tracking_segments],
        "warnings": list(map_result.warnings),
        "metrics": dict(map_result.metrics),
        "floor_plane": map_result.floor_plane,
        "occupancy_meta": (
            {k: v for k, v in map_result.occupancy_grid.items() if k != "grid"} if map_result.occupancy_grid else None
        ),
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "manifest_path": str(manifest_path),
        "point_cloud_path": str(pc_path),
        "trajectory_path": str(traj_path),
        "orb_index_path": str(orb_index_path),
        "occupancy_grid_path": occ_path,
        "keyframes_dir": str(kf_dir),
    }


def load_map_artifacts(map_dir: str | Path) -> MapResult:
    """Load a persisted MapResult from disk."""
    root = Path(map_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    intrinsics = CameraIntrinsics.from_dict(manifest["intrinsics"])

    with np.load(root / "point_cloud.npz", allow_pickle=False) as pc:
        point_cloud = PointCloudData(
            xyz=np.asarray(pc["xyz"], dtype=np.float64),
            rgb=np.asarray(pc["rgb"], dtype=np.uint8),
            errors=np.asarray(pc["errors"], dtype=np.float32) if "errors" in pc else np.empty((0,), dtype=np.float32),
        )

    keyframes: list[KeyframeData] = []
    with np.load(root / "orb_index.npz", allow_pickle=False) as orb_npz:
        for idx, meta in enumerate(manifest.get("keyframes", [])):
            desc = orb_npz[f"desc_{idx}"]
            keyframes.append(
                KeyframeData(
                    keyframe_id=meta["keyframe_id"],
                    frame_idx=int(meta["frame_idx"]),
                    timestamp_s=float(meta["timestamp_s"]),
                    image_path=meta["image_path"],
                    width=int(meta["width"]),
                    height=int(meta["height"]),
                    rotation_cw=np.asarray(meta["rotation_cw"], dtype=np.float64),
                    translation_cw=np.asarray(meta["translation_cw"], dtype=np.float64),
                    position_xyz=np.asarray(meta["position_xyz"], dtype=np.float64),
                    heading_deg=float(meta["heading_deg"]),
                    keypoints_xy=np.asarray(orb_npz[f"kps_{idx}"], dtype=np.float32),
                    descriptors=desc if desc.size > 0 else None,
                    kp_to_point3d=np.asarray(orb_npz[f"pt3d_{idx}"], dtype=np.int32),
                    node_id=str(meta.get("node_id", "")),
                )
            )

    occupancy_grid = None
    occ_file = root / "occupancy_grid.npz"
    if occ_file.exists():
        with np.load(occ_file, allow_pickle=False) as occ_npz:
            occ_meta = manifest.get("occupancy_meta") or {}
            occupancy_grid = {
                "grid": np.asarray(occ_npz["grid"], dtype=np.uint8),
                "origin_xy": tuple(float(v) for v in occ_npz["origin_xy"]),
                "resolution_m": float(occ_npz["resolution_m"][0]),
                **occ_meta,
            }

    segments = [TrackingSegment(**seg) for seg in manifest.get("tracking_segments", [])]
    return MapResult(
        engine=str(manifest.get("engine", "pycolmap")),
        keyframes=keyframes,
        point_cloud=point_cloud,
        intrinsics=intrinsics,
        scale_factor=float(manifest.get("scale_factor", 1.0)),
        is_scale_calibrated=bool(manifest.get("is_scale_calibrated", False)),
        tracking_segments=segments,
        warnings=list(manifest.get("warnings", [])),
        metrics=dict(manifest.get("metrics", {})),
        floor_plane=manifest.get("floor_plane"),
        occupancy_grid=occupancy_grid,
    )
