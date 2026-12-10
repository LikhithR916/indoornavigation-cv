"""Tests for walking ETA/steps, nearest-facility shortcuts, QR anchor fallback, and audio guidance."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from modules.audio_guidance import render_audio_guidance_html
from modules.calibration import estimate_fallback_intrinsics
from modules.guidance import compute_heading_error_deg, estimate_walking_metrics
from modules.indoor_map import IndoorMap
from modules.live_localizer import LiveCameraLocalizer
from modules.qr_anchor import detect_qr_anchor
from modules.slam.base import MapResult, PointCloudData
from modules.storage import StorageManager


def _make_qr_rgb(payload: str, size_px: int = 240, pad_px: int = 40) -> np.ndarray:
    enc = cv2.QRCodeEncoder.create()  # type: ignore[attr-defined]
    raw = enc.encode(payload)
    scaled = cv2.resize(raw, (size_px, size_px), interpolation=cv2.INTER_NEAREST)
    padded = cv2.copyMakeBorder(scaled, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(padded, cv2.COLOR_GRAY2RGB)


class AccessibilityAndQRTests(unittest.TestCase):
    def test_walking_eta_and_step_count_metrics(self):
        uncal = estimate_walking_metrics(10.0, is_calibrated=False)
        self.assertFalse(uncal["calibrated"])
        self.assertIn("uncalibrated", uncal["eta_text"])
        self.assertIn("uncalibrated", uncal["steps_text"])

        cal = estimate_walking_metrics(
            16.0, is_calibrated=True, walking_speed_mps=0.80, profile="men", uk_shoe_size=8.0
        )
        self.assertTrue(cal["calibrated"])
        self.assertAlmostEqual(cal["eta_seconds"], 20.0)
        self.assertEqual(cal["eta_text"], "20 sec")
        self.assertGreater(cal["steps_max"], cal["steps_min"])

    def test_nearest_facility_and_heading_error(self):
        m = IndoorMap(is_scale_calibrated=True)
        m.add_location("here", "Corridor 1", category="Corridor", x=0.0, y=0.0)
        m.add_location("exit_far", "South Exit", category="Entrance / Exit", x=20.0, y=0.0)
        m.add_location("exit_near", "North Exit", category="Entrance / Exit", x=0.0, y=5.0)
        m.add_location("lift", "Main Elevator", category="Elevator", x=6.0, y=0.0)
        m.connect("here", "exit_far", distance=20.0)
        m.connect("here", "exit_near", distance=5.0, connection_type="stairs", accessible=False)
        m.connect("here", "lift", distance=6.0)
        m.connect("lift", "exit_far", distance=14.0)

        res_any = m.find_nearest_by_category("here", ("entrance", "exit"))
        self.assertTrue(res_any["found"])
        self.assertEqual(res_any["destination_id"], "exit_near")

        # Accessible-only skips stairs to North Exit and routes to South Exit
        res_acc = m.find_nearest_by_category("here", ("entrance", "exit"), accessible_only=True)
        self.assertTrue(res_acc["found"])
        self.assertEqual(res_acc["destination_id"], "exit_far")

        # Heading error: user at (0,0) facing 0 deg (+X), next node exit_near at (0,5) -> +90 deg
        err = compute_heading_error_deg(m, ["here", "exit_near"], (0.0, 0.0), 0.0)
        self.assertAlmostEqual(err, 90.0)

    def test_qr_anchor_detection_persistence_and_localizer_fallback(self):
        qr_img = _make_qr_rgb("LOC:ROOM-204")
        det = detect_qr_anchor(qr_img)
        self.assertIsNotNone(det)
        assert det is not None
        self.assertEqual(det.payload, "LOC:ROOM-204")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            st = StorageManager(root / "qr.db", root / "img", root / "feat", root / "maps")
            env = st.create_environment("QR Building")
            loc = st.add_location(env["environment_id"], "Room 204", x=4.0, y=2.0, qr_code="LOC:ROOM-204")
            self.assertEqual(loc["qr_code"], "LOC:ROOM-204")

            imap = st.load_indoor_map(env["environment_id"])
            empty_map = MapResult(
                engine="pycolmap",
                keyframes=[],
                point_cloud=PointCloudData(xyz=np.empty((0, 3)), rgb=np.empty((0, 3), dtype=np.uint8)),
                intrinsics=estimate_fallback_intrinsics(320, 320),
            )
            localizer = LiveCameraLocalizer()
            res = localizer.localize_frame(qr_img, empty_map, indoor_map=imap)
            self.assertTrue(res["localized"])
            self.assertEqual(res["nearest_node_id"], loc["location_id"])
            self.assertEqual(res["qr_payload"], "LOC:ROOM-204")

    def test_audio_guidance_html_generation(self):
        html = render_audio_guidance_html(
            "Turn left in 5 metres",
            event_kind="turn",
            heading_error_deg=15.0,
            enable_tts=True,
            enable_earcons=True,
            enable_sonic_compass=True,
        )
        self.assertIn("speechSynthesis", html)
        self.assertIn("AudioContext", html)
        self.assertIn("Sonic Compass", html)


if __name__ == "__main__":
    unittest.main()
