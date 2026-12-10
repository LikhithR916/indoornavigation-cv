"""Tests for OCR pattern filtering, multi-frame voting, live localization rejection, and temporal filter."""

from __future__ import annotations

import tempfile
import unittest

import cv2
import numpy as np

from modules.calibration import estimate_fallback_intrinsics
from modules.guidance import build_turn_instructions, evaluate_live_navigation_progress
from modules.indoor_map import IndoorMap
from modules.live_localizer import LiveCameraLocalizer, LiveLocalizationConfig, TemporalPoseFilter
from modules.ocr import (
    BaseOCRBackend,
    OCRBox,
    detect_room_signs_in_map,
    evaluate_ocr_predictions,
    matches_room_patterns,
    normalize_sign_text,
)
from modules.slam.base import KeyframeData, MapResult, PointCloudData, PoseResult
from modules.slam.pycolmap_mapper import PyColmapMapper


class _StubOCR(BaseOCRBackend):
    name = "stub_ocr"

    def __init__(self, frame_boxes: dict[int, list[OCRBox]]) -> None:
        self._frame_boxes = frame_boxes

    @classmethod
    def is_available(cls):
        return True, "stub"

    def detect(self, image_rgb: np.ndarray) -> list[OCRBox]:
        # Identify frame by pixel[0, 0, 0] marker in test images
        idx = int(image_rgb[0, 0, 0])
        return self._frame_boxes.get(idx, [])


class OCRAndLiveLocalizationTests(unittest.TestCase):
    def test_ocr_pattern_filtering_and_voting(self):
        self.assertTrue(matches_room_patterns("a - 204"))
        self.assertTrue(matches_room_patterns("LAB 3"))
        self.assertTrue(matches_room_patterns("Room 101"))
        self.assertFalse(matches_room_patterns("Welcome to building", [r"\b[A-Z]-\d{3}\b"]))
        self.assertEqual(normalize_sign_text(" lab  3 "), "LAB 3")

        with tempfile.TemporaryDirectory() as tmp:
            kfs = []
            for i in range(3):
                img = np.full((120, 160, 3), i, dtype=np.uint8)
                p = f"{tmp}/kf_{i}.png"
                cv2.imwrite(p, img)
                kfs.append(
                    KeyframeData(
                        keyframe_id=f"kf_{i}",
                        frame_idx=i,
                        timestamp_s=float(i),
                        image_path=p,
                        width=160,
                        height=120,
                        rotation_cw=np.eye(3),
                        translation_cw=np.array([-float(i) * 0.5, 0.0, 0.0]),
                        position_xyz=np.array([float(i) * 0.5, 0.0, 1.4]),
                        heading_deg=0.0,
                        keypoints_xy=np.empty((0, 2), dtype=np.float32),
                        descriptors=None,
                        kp_to_point3d=np.empty((0,), dtype=np.int32),
                    )
                )

            m_res = MapResult(
                engine="pycolmap",
                keyframes=kfs,
                point_cloud=PointCloudData(xyz=np.empty((0, 3)), rgb=np.empty((0, 3), dtype=np.uint8)),
                intrinsics=estimate_fallback_intrinsics(160, 120),
                is_scale_calibrated=True,
            )
            stub = _StubOCR(
                {
                    0: [
                        OCRBox("A-204", "A-204", 0.72, (40, 40, 120, 80), (80, 60)),
                        OCRBox("NOISE", "NOISE", 0.9, (0, 0, 10, 10), (5, 5)),
                    ],
                    1: [OCRBox("A - 204", "A-204", 0.76, (45, 40, 125, 80), (85, 60))],
                    2: [OCRBox("A-204", "A-204", 0.74, (50, 40, 130, 80), (90, 60))],
                }
            )
            out = detect_room_signs_in_map(m_res, backend=stub)
            self.assertEqual(len(out["detections"]), 1)
            det = out["detections"][0]
            self.assertEqual(det["normalized_text"], "A-204")
            self.assertEqual(det["frame_count"], 3)
            self.assertGreater(det["confidence"], 0.85)

            metrics = evaluate_ocr_predictions(
                {"f1": ["A-204", "LAB 3"], "f2": ["101"]}, {"f1": ["A-204"], "f2": ["101"]}
            )
            self.assertAlmostEqual(metrics["precision"], 2 / 3, places=3)
            self.assertAlmostEqual(metrics["recall"], 1.0, places=3)

    def test_temporal_filter_prevents_single_frame_jump_and_hysteresis(self):
        filt = TemporalPoseFilter(LiveLocalizationConfig(max_single_frame_jump_m=3.0, hysteresis_frames=2))
        p1 = PoseResult(True, np.array([1.0, 0.0, 1.4]), 0.0, 0.85, 25, 40, nearest_node_id="n1")
        r1 = filt.update(p1, is_calibrated=True)
        self.assertEqual(r1.nearest_node_id, "n1")

        # Single weak outlier frame 12 m away should be held back
        weak_jump = PoseResult(True, np.array([13.0, 0.0, 1.4]), 45.0, 0.50, 12, 18, nearest_node_id="n9")
        r2 = filt.update(weak_jump, is_calibrated=True)
        self.assertEqual(r2.nearest_node_id, "n1")
        self.assertLess(r2.position_xyz[0], 2.0)

        # Second consistent frame confirms transition
        r3 = filt.update(weak_jump, is_calibrated=True)
        self.assertEqual(r3.nearest_node_id, "n9")

    def test_live_localizer_rejects_blank_and_low_inliers(self):
        m_res = MapResult(
            engine="pycolmap",
            keyframes=[],
            point_cloud=PointCloudData(xyz=np.empty((0, 3)), rgb=np.empty((0, 3), dtype=np.uint8)),
            intrinsics=estimate_fallback_intrinsics(320, 240),
        )
        loc = LiveCameraLocalizer(mapper=PyColmapMapper())
        blank = np.full((240, 320, 3), 120, dtype=np.uint8)
        res = loc.localize_frame(blank, m_res)
        self.assertFalse(res["localized"])
        self.assertIsNone(res["nearest_node_id"])

    def test_routing_admissibility_avoid_stairs_and_live_progress(self):
        m = IndoorMap(is_scale_calibrated=True)
        m.add_location("a", "Lobby", floor="1", x=0.0, y=0.0)
        m.add_location("b", "Stairs", floor="1", x=5.0, y=0.0)
        m.add_location("c", "Room 201", floor="2", x=5.0, y=5.0)
        m.add_location("d", "Lift", floor="1", x=0.0, y=8.0)

        m.connect("a", "b", distance=5.0, connection_type="corridor")
        m.connect("b", "c", distance=6.0, connection_type="stairs", accessible=False)
        m.connect("a", "d", distance=8.0, connection_type="corridor")
        m.connect("d", "c", distance=7.0, connection_type="elevator", accessible=True)

        ok, violations = m.validate_heuristic_admissibility()
        self.assertTrue(ok, msg=f"Unexpected violations: {violations}")

        # Shortest route uses stairs (11.0); avoid_stairs forces elevator (15.0)
        self.assertEqual(m.find_route("a", "c", algorithm="A*"), ["a", "b", "c"])
        self.assertEqual(m.find_route("a", "c", algorithm="A*", avoid_stairs=True), ["a", "d", "c"])

        # Disabled edge forces detour
        self.assertEqual(
            m.find_route("a", "c", algorithm="A*", avoid_edges={("a", "b"), ("b", "a")}),
            ["a", "d", "c"],
        )

        # Live guidance progress, deviation & arrival
        dirs = build_turn_instructions(m, ["a", "b", "c"])
        self.assertTrue(any("m" in line for line in dirs))

        prog_dev = evaluate_live_navigation_progress(m, ["a", "b", "c"], "c", [0.0, 8.0, 0.0], "d")
        self.assertTrue(prog_dev["deviated"])
        self.assertEqual(prog_dev["status"], "rerouted")

        prog_arr = evaluate_live_navigation_progress(m, ["a", "d", "c"], "c", [5.0, 5.2, 0.0], "c")
        self.assertEqual(prog_arr["status"], "arrived")
