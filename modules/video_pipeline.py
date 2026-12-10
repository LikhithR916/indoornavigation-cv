"""End-to-end Video -> SLAM -> Scale -> Floor Align -> Occupancy Grid -> OCR -> Auto Graph pipeline."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
from typing import Any, Sequence

from modules.calibration import CameraIntrinsics
from modules.door_detector import detect_doors_in_map
from modules.map_builder import align_floor_plane_z_up, build_occupancy_grid_2d, generate_navigation_graph
from modules.ocr import available_ocr_backends, detect_room_signs_in_map
from modules.scale import apply_scale_to_map, detect_aruco_scale
from modules.slam.base import MapResult, ProgressCallback
from modules.slam.registry import get_mapper
from modules.storage import StorageManager


def run_video_to_map_pipeline(
    storage: StorageManager,
    environment_id: str,
    video_path: str | Path,
    floor: str = "Ground",
    engine: str = "pycolmap",
    camera_id: str = "",
    aruco_dict: str | None = "DICT_4X4_50",
    aruco_marker_size_m: float | None = None,
    run_ocr: bool = True,
    run_door_detection: bool = True,
    ocr_engine: str = "auto",
    ocr_patterns: Sequence[str] | None = None,
    actor_role: str = "admin",
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Build a complete indoor navigation floor map from a walkthrough video and persist to SQLite."""
    intrinsics: CameraIntrinsics | None = None
    if camera_id:
        intrinsics = storage.get_camera_profile(camera_id)

    mapper = get_mapper(engine)
    with tempfile.TemporaryDirectory(prefix="indnav_slam_") as tmp:
        map_result: MapResult = mapper.build_map(
            video_path=video_path,
            work_dir=tmp,
            intrinsics=intrinsics,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Mapping job cancelled.")

        scale_method = "uncalibrated"
        if aruco_dict and aruco_marker_size_m and float(aruco_marker_size_m) > 0:
            if progress_cb:
                progress_cb(0.90, "Checking keyframes for ArUco metric scale markers...")
            scale_res = detect_aruco_scale(
                map_result.keyframes,
                map_result.intrinsics,
                marker_size_m=float(aruco_marker_size_m),
                dict_name=aruco_dict,
                current_scale=map_result.scale_factor,
            )
            if scale_res.success:
                apply_scale_to_map(map_result, scale_res.scale_factor, is_calibrated=True)
                scale_method = f"aruco:{aruco_dict}"
            else:
                map_result.warnings.append(scale_res.message)

        if progress_cb:
            progress_cb(0.93, "Aligning ground plane (RANSAC Z-up) & 2D occupancy grid...")
        align_floor_plane_z_up(map_result)
        build_occupancy_grid_2d(map_result)

        ocr_detections: list[dict[str, Any]] = []
        if run_ocr:
            backends = available_ocr_backends()
            if any(v["available"] for v in backends.values()):
                if progress_cb:
                    progress_cb(0.95, "Detecting room numbers & signage (OCR)...")
                try:
                    ocr_out = detect_room_signs_in_map(
                        map_result,
                        patterns=ocr_patterns,
                        engine=ocr_engine,
                    )
                    ocr_detections = ocr_out["detections"]
                except Exception as exc:
                    map_result.warnings.append(f"OCR step skipped: {exc}")

        door_detections: list[dict[str, Any]] = []
        if run_door_detection:
            if progress_cb:
                progress_cb(0.96, "Detecting doorways & entrances on keyframes...")
            try:
                door_detections = detect_doors_in_map(map_result)
            except Exception as exc:
                map_result.warnings.append(f"Doorway detection skipped: {exc}")

        if progress_cb:
            progress_cb(0.97, "Generating automatic navigation graph & saving to database...")
        graph = generate_navigation_graph(
            map_result,
            ocr_detections=ocr_detections,
            door_detections=door_detections,
            floor=floor,
        )

        saved_map = storage.save_slam_map(
            environment_id=environment_id,
            floor=floor,
            map_result=map_result,
            camera_id=camera_id,
            scale_method=scale_method,
            actor_role=actor_role,
        )
        id_map = storage.save_auto_graph(
            environment_id=environment_id,
            map_id=saved_map["map_id"],
            graph_data=graph,
            replace_auto=True,
            actor_role=actor_role,
        )
        if ocr_detections:
            storage.save_ocr_detections(
                map_id=saved_map["map_id"],
                environment_id=environment_id,
                detections=ocr_detections,
                node_id_map=id_map,
                actor_role=actor_role,
            )

        storage.record_history(
            environment_id=environment_id,
            event_type="slam_map_built",
            status="ready",
            details=(
                f"Floor={floor}, engine={map_result.engine}, keyframes={len(map_result.keyframes)}, "
                f"pts3d={len(map_result.point_cloud.xyz)}, nodes={len(graph['locations'])}, "
                f"ocr={len(ocr_detections)}, doors={len(door_detections)}, calibrated={map_result.is_scale_calibrated}"
            ),
        )

    if progress_cb:
        progress_cb(1.0, "Map build complete.")

    return {
        "map": saved_map,
        "keyframes": len(map_result.keyframes),
        "points3d": int(len(map_result.point_cloud.xyz)),
        "nodes_created": len(graph["locations"]),
        "edges_created": len(graph["connections"]),
        "ocr_detections": len(ocr_detections),
        "door_detections": len(door_detections),
        "lost_segments": [s.to_dict() for s in map_result.tracking_segments if s.status == "lost"],
        "warnings": map_result.warnings,
        "is_scale_calibrated": map_result.is_scale_calibrated,
    }
