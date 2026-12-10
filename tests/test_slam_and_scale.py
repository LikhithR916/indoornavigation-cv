"""Tests for checkerboard calibration, metric scale, floor-plane alignment, occupancy grid, and auto graph."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from modules.calibration import (
    calibrate_from_checkerboard_images,
    estimate_fallback_intrinsics,
)
from modules.indoor_map import IndoorMap
from modules.map_builder import align_floor_plane_z_up, build_occupancy_grid_2d, generate_navigation_graph
from modules.scale import (
    apply_scale_to_map,
    calibrate_scale_two_points,
    detect_aruco_scale,
    evaluate_scale_error,
    format_distance,
)
from modules.slam.base import KeyframeData, MapResult, PointCloudData, load_map_artifacts, save_map_artifacts


def _make_synthetic_map(rotated: bool = False) -> MapResult:
    intr = estimate_fallback_intrinsics(640, 480)
    # Create an L-shaped trajectory in XY at Z=1.5m
    coords = [
        [0.0, 0.0, 1.5],
        [2.0, 0.0, 1.5],
        [4.0, 0.0, 1.5],
        [6.0, 0.0, 1.5],
        [6.0, 2.0, 1.5],
        [6.0, 4.0, 1.5],
    ]
    # Floor points (z=0) and wall points (z=1.0)
    rng = np.random.default_rng(7)
    floor_pts = np.column_stack([rng.uniform(-1, 8, 80), rng.uniform(-1, 6, 80), np.zeros(80)])
    wall_pts = np.column_stack([np.linspace(-0.5, 7.0, 60), np.full(60, -1.2), rng.uniform(0.3, 1.8, 60)])
    pts_xyz = np.vstack([floor_pts, wall_pts])
    pts_rgb = np.full((len(pts_xyz), 3), 180, dtype=np.uint8)

    if rotated:
        # Tilt the world by 25 deg around X to verify RANSAC Z-up recovery
        a = math.radians(25.0)
        R_tilt = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    else:
        R_tilt = np.eye(3)

    pts_xyz = (R_tilt @ pts_xyz.T).T
    kfs: list[KeyframeData] = []
    for idx, c in enumerate(coords):
        pos = R_tilt @ np.array(c, dtype=np.float64)
        R_cw = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64) @ R_tilt.T
        t_cw = -(R_cw @ pos)
        kfs.append(
            KeyframeData(
                keyframe_id=f"kf_{idx:05d}",
                frame_idx=idx * 10,
                timestamp_s=float(idx),
                image_path="",
                width=640,
                height=480,
                rotation_cw=R_cw,
                translation_cw=t_cw,
                position_xyz=pos,
                heading_deg=0.0,
                keypoints_xy=np.empty((0, 2), dtype=np.float32),
                descriptors=None,
                kp_to_point3d=np.empty((0,), dtype=np.int32),
            )
        )

    return MapResult(
        engine="pycolmap",
        keyframes=kfs,
        point_cloud=PointCloudData(xyz=pts_xyz, rgb=pts_rgb),
        intrinsics=intr,
        scale_factor=1.0,
        is_scale_calibrated=False,
    )


class SlamScaleMapBuilderTests(unittest.TestCase):
    def test_fallback_intrinsics_warns_and_checkerboard_rejects_blank(self):
        intr = estimate_fallback_intrinsics(640, 480)
        self.assertFalse(intr.is_calibrated)
        self.assertIn("uncalibrated", intr.warning.lower())

        blank = [np.full((240, 320, 3), 128, dtype=np.uint8) for _ in range(4)]
        cal = calibrate_from_checkerboard_images(blank)
        self.assertFalse(cal.success)

    def test_two_point_scale_calibration_and_error_reporting(self):
        m_res = _make_synthetic_map()
        sc = calibrate_scale_two_points([0.0, 0.0, 0.0], [2.0, 0.0, 0.0], measured_distance_m=4.0)
        self.assertTrue(sc.success)
        self.assertAlmostEqual(sc.scale_factor, 2.0)

        apply_scale_to_map(m_res, sc.scale_factor, is_calibrated=True)
        self.assertTrue(m_res.is_scale_calibrated)
        self.assertAlmostEqual(m_res.keyframes[1].position_xyz[0], 4.0)

        # Idempotent re-application of same scale factor
        apply_scale_to_map(m_res, 2.0, is_calibrated=True)
        self.assertAlmostEqual(m_res.keyframes[1].position_xyz[0], 4.0)

        err = evaluate_scale_error([0.0, 0.0], [4.0, 0.0], independent_measured_m=3.95)
        self.assertAlmostEqual(err["abs_error_m"], 0.05)
        self.assertIn("metres (calibrated)", format_distance(4.0, True))
        self.assertIn("relative units (uncalibrated)", format_distance(4.0, False))

    def test_aruco_auto_scale_triangulation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intr = estimate_fallback_intrinsics(640, 480, hfov_deg=60.0)
            K = intr.camera_matrix()
            marker_img = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 3, 220)
            marker_padded = np.full((300, 300), 255, dtype=np.uint8)
            marker_padded[40:260, 40:260] = marker_img
            # Known 3D planar square in world z=2.0 with side 0.40 m (SLAM units = 0.20 -> true scale = 2.0)
            src_quad = np.array([[40, 40], [260, 40], [260, 260], [40, 260]], dtype=np.float32)
            pts_3d_slam = np.array(
                [[-0.10, -0.10, 2.0], [0.10, -0.10, 2.0], [0.10, 0.10, 2.0], [-0.10, 0.10, 2.0]],
                dtype=np.float64,
            )
            kfs = []
            for idx, cam_x in enumerate([-0.35, 0.35]):
                R_cw = np.eye(3, dtype=np.float64)
                pos = np.array([cam_x, 0.0, 0.0], dtype=np.float64)
                t_cw = -(R_cw @ pos)
                proj, _ = cv2.projectPoints(pts_3d_slam, R_cw, t_cw, K, np.zeros(5))
                H, _ = cv2.findHomography(src_quad, proj.reshape(-1, 2).astype(np.float32))
                rendered = cv2.warpPerspective(marker_padded, H, (640, 480), borderValue=255)
                img_path = root / f"kf_{idx}.png"
                cv2.imwrite(str(img_path), rendered)
                kfs.append(
                    KeyframeData(
                        keyframe_id=f"kf_{idx}",
                        frame_idx=idx,
                        timestamp_s=float(idx),
                        image_path=str(img_path),
                        width=640,
                        height=480,
                        rotation_cw=R_cw,
                        translation_cw=t_cw,
                        position_xyz=pos,
                        heading_deg=0.0,
                        keypoints_xy=np.empty((0, 2), dtype=np.float32),
                        descriptors=None,
                        kp_to_point3d=np.empty((0,), dtype=np.int32),
                    )
                )
            res = detect_aruco_scale(kfs, intr, marker_size_m=0.40, dict_name="DICT_4X4_50")
            self.assertTrue(res.success, msg=res.message)
            self.assertEqual(res.detected_marker_ids, [3])
            self.assertAlmostEqual(res.scale_factor, 2.0, delta=0.25)

    def test_floor_plane_alignment_occupancy_grid_and_auto_graph(self):
        m_res = _make_synthetic_map(rotated=True)
        m_res.is_scale_calibrated = True
        align_floor_plane_z_up(m_res)
        self.assertIsNotNone(m_res.floor_plane)
        # Floor points should now sit near Z = 0
        z_low = float(np.percentile(m_res.point_cloud.xyz[:, 2], 15))
        self.assertLess(abs(z_low), 0.35)

        occ = build_occupancy_grid_2d(m_res, resolution_m=0.3)
        self.assertGreater(occ["free_cells"], 5)
        self.assertGreater(occ["blocked_cells"], 5)

        ocr_signs = [
            {
                "text": "A-204",
                "normalized_text": "A-204",
                "confidence": 0.92,
                "position_xyz": m_res.keyframes[-1].position_xyz.tolist(),
            }
        ]
        graph = generate_navigation_graph(m_res, ocr_detections=ocr_signs, floor="2")
        self.assertGreaterEqual(len(graph["locations"]), 3)
        self.assertGreaterEqual(len(graph["connections"]), 2)
        self.assertTrue(any(n["name"] == "A-204" for n in graph["locations"]))
        self.assertTrue(all(n["node_source"] == "auto" and not n["confirmed"] for n in graph["locations"]))

        # Verify heuristic admissibility on auto-generated graph
        imap = IndoorMap(is_scale_calibrated=True)
        for n in graph["locations"]:
            imap.add_location(n["location_id"], n["name"], floor=n["floor"], category=n["category"], x=n["x"], y=n["y"])
        for e in graph["connections"]:
            imap.connect(e["source_id"], e["target_id"], distance=e["distance"], connection_type=e["connection_type"])
        ok, msgs = imap.validate_heuristic_admissibility()
        self.assertTrue(ok, msg=f"Admissibility failed: {msgs}")

    def test_map_artifact_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            m_res = _make_synthetic_map()
            build_occupancy_grid_2d(m_res)
            save_map_artifacts(m_res, tmp)
            loaded = load_map_artifacts(tmp)
            self.assertEqual(len(loaded.keyframes), len(m_res.keyframes))
            self.assertEqual(len(loaded.point_cloud.xyz), len(m_res.point_cloud.xyz))
            self.assertIsNotNone(loaded.occupancy_grid)
