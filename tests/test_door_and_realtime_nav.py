"""Unit and integration tests for visual doorway detection and continuous real-time navigation."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.calibration import CameraIntrinsics
from modules.door_detector import detect_doors_in_frame, detect_doors_in_map, draw_door_detections
from modules.indoor_map import IndoorMap
from modules.map_builder import generate_navigation_graph
from modules.realtime_nav import RealtimeNavigationController
from modules.slam.base import KeyframeData, MapResult, PointCloudData


def _render_doorway_image(width: int = 480, height: int = 360) -> np.ndarray:
    """Create a realistic synthetic hallway frame containing a framed doorway opening."""
    img = np.full((height, width, 3), (205, 195, 185), dtype=np.uint8)
    # Subtle wall texture
    rng = np.random.default_rng(7)
    noise = rng.integers(-8, 9, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # Outer wood frame
    cv2.rectangle(img, (150, 42), (330, 345), (120, 62, 32), -1)
    # Dark interior doorway opening
    cv2.rectangle(img, (166, 56), (314, 345), (36, 42, 54), -1)
    # Inner room window / door handle detail
    cv2.rectangle(img, (215, 110), (265, 220), (84, 96, 116), -1)
    return img


def _qr_image(payload: str, size: int = 240) -> np.ndarray:
    enc = cv2.QRCodeEncoder.create()
    mat = enc.encode(payload)
    mat_u8 = np.where(mat > 0, 255, 0).astype(np.uint8)
    resized = cv2.resize(mat_u8, (size, size), interpolation=cv2.INTER_NEAREST)
    padded = cv2.copyMakeBorder(resized, 36, 36, 36, 36, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(padded, cv2.COLOR_GRAY2RGB)


class DoorAndRealtimeNavTests(unittest.TestCase):
    def test_door_detection_finds_framed_door_and_ignores_blank_wall(self) -> None:
        door_rgb = _render_doorway_image()
        blank_rgb = np.full((360, 480, 3), 210, dtype=np.uint8)

        doors = detect_doors_in_frame(door_rgb)
        self.assertGreaterEqual(len(doors), 1)
        x1, _, x2, _ = doors[0].bbox_xyxy
        self.assertGreaterEqual(x1, 130.0)
        self.assertLessEqual(x2, 350.0)

        annotated = draw_door_detections(door_rgb, doors)
        self.assertEqual(annotated.shape, door_rgb.shape)
        self.assertEqual(detect_doors_in_frame(blank_rgb), [])

        # Segmentation fusion boost check
        class_map = np.zeros(door_rgb.shape[:2], dtype=np.uint8)
        class_map[56:345, 166:314] = 14
        seg = {"class_map": class_map, "id2label": {0: "wall", 14: "door"}}
        fused = detect_doors_in_frame(door_rgb, segmentation=seg)
        self.assertTrue(any(d.source == "segformer+geometry" for d in fused))

    def test_multi_frame_door_clustering_and_graph_attachment(self) -> None:
        intr = CameraIntrinsics(width=480, height=360, fx=380.0, fy=380.0, cx=240.0, cy=180.0)
        door_img = _render_doorway_image()
        with tempfile.TemporaryDirectory() as tmp:
            kfs: list[KeyframeData] = []
            for i in range(4):
                p = Path(tmp) / f"kf_{i}.jpg"
                cv2.imwrite(str(p), cv2.cvtColor(door_img, cv2.COLOR_RGB2BGR))
                R = np.eye(3, dtype=np.float64)
                pos = np.array([float(i) * 1.5, 0.0, 1.4], dtype=np.float64)
                kfs.append(
                    KeyframeData(
                        keyframe_id=f"kf_{i}",
                        frame_idx=i * 10,
                        timestamp_s=float(i),
                        image_path=str(p),
                        width=480,
                        height=360,
                        rotation_cw=R,
                        translation_cw=-(R @ pos),
                        position_xyz=pos,
                        heading_deg=0.0,
                        keypoints_xy=np.zeros((0, 2), dtype=np.float32),
                        descriptors=None,
                        kp_to_point3d=np.zeros((0,), dtype=np.int32),
                    )
                )
            map_res = MapResult(
                engine="pycolmap",
                intrinsics=intr,
                keyframes=kfs,
                point_cloud=PointCloudData(
                    xyz=np.array([[2.0, 0.0, 1.4], [2.5, 1.6, 1.4]], dtype=np.float64),
                    rgb=np.full((2, 3), 200, dtype=np.uint8),
                ),
                is_scale_calibrated=True,
                scale_factor=1.0,
            )
            doors = detect_doors_in_map(map_res, cluster_radius=2.5)
            self.assertGreaterEqual(len(doors), 1)

            graph = generate_navigation_graph(map_res, door_detections=doors, floor="Ground")
            cats = {n["category"] for n in graph["locations"]}
            self.assertIn("Entrance / Exit", cats)
            self.assertGreaterEqual(len(graph["connections"]), 1)

    def test_realtime_navigation_controller_progress_reroute_and_arrival(self) -> None:
        imap = IndoorMap(name="Live Wing", is_scale_calibrated=True)
        imap.add_location(
            "start", "Entrance", floor="Ground", category="Entrance / Exit", x=0.0, y=0.0, qr_code="NODE:START"
        )
        imap.add_location(
            "junc", "Central Junction", floor="Ground", category="Junction", x=10.0, y=0.0, qr_code="NODE:JUNC"
        )
        imap.add_location("alt", "Side Hall", floor="Ground", category="Corridor", x=10.0, y=10.0, qr_code="NODE:ALT")
        imap.add_location("dest", "Lab 204", floor="Ground", category="Room", x=22.0, y=0.0, qr_code="NODE:DEST")
        imap.connect("start", "junc", 10.0, bidirectional=True)
        imap.connect("junc", "dest", 12.0, bidirectional=True)
        imap.connect("junc", "alt", 10.0, bidirectional=True)
        imap.connect("alt", "dest", 16.0, bidirectional=True)

        ctrl = RealtimeNavigationController(
            indoor_map=imap,
            destination_id="dest",
            algorithm="A*",
            min_loc_interval_s=0.0,
        )

        # 1. Start frame -> plans Start -> Junc -> Dest
        s1 = ctrl.process_frame(_qr_image("NODE:START"), force=True)
        self.assertTrue(s1["localized"])
        self.assertEqual(s1["location_id"], "start")
        self.assertEqual(s1["route_status"], "planned")
        self.assertEqual(s1["audio_event"], "localized")
        self.assertNotIn("uncalibrated", s1["eta_text"])

        # 2. Mid-route on Junction
        s2 = ctrl.process_frame(_qr_image("NODE:JUNC"), force=True)
        self.assertEqual(s2["location_id"], "junc")
        self.assertEqual(s2["route_status"], "on_route")
        self.assertFalse(s2["deviation"]["deviated"])

        # 3. Off-route Side Hall -> auto-reroute
        s3 = ctrl.process_frame(_qr_image("NODE:ALT"), force=True)
        self.assertEqual(s3["location_id"], "alt")
        self.assertTrue(s3["deviation"]["deviated"])
        self.assertEqual(s3["audio_event"], "rerouted")
        self.assertEqual(s3["plan"]["route"][0], "alt")

        # 4. Arrival at Destination -> arrived + HUD renders cleanly
        dest_frame = _qr_image("NODE:DEST")
        s4 = ctrl.process_frame(dest_frame, force=True)
        self.assertEqual(s4["route_status"], "arrived")
        self.assertEqual(s4["audio_event"], "arrived")
        hud = ctrl.render_hud_frame(dest_frame)
        self.assertEqual(hud.shape, dest_frame.shape)
        # Verify AR beacon & left-turn blue floor chevrons paint distinctly on lower floor pixels
        self.assertGreater(int(np.sum(np.abs(hud.astype(np.int16) - dest_frame.astype(np.int16)))), 5000)

        from modules.realtime_nav import draw_realtime_nav_hud

        turn_hud = draw_realtime_nav_hud(
            dest_frame,
            {
                "localized": True,
                "location_name": "Entrance",
                "confidence": 0.9,
                "route_status": "on_route",
                "next_instruction": "Turn left at Central Junction.",
                "heading_error_deg": 45.0,
                "plan": s1["plan"],
                "user_pos_xy": (0.0, 0.0),
                "heading_deg": 0.0,
            },
            indoor_map=imap,
        )
        # Cyan/blue channel dominance in lower floor chevrons
        floor_roi = turn_hud[int(turn_hud.shape[0] * 0.58) : int(turn_hud.shape[0] * 0.92), :]
        self.assertGreater(int(np.sum(floor_roi[:, :, 2] > floor_roi[:, :, 0] + 40)), 50)


if __name__ == "__main__":
    unittest.main()
