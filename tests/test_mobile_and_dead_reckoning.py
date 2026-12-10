"""Tests for mobile rear-camera config, IMU pedometer dead-reckoning, OCR fallback skip, and LAN TLS."""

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
from modules.camera import build_mobile_video_constraints, get_webrtc_rtc_configuration
from modules.dead_reckoning import (
    AccelerometerStepDetector,
    StepDeadReckoning,
    render_mobile_sensor_hud_html,
)
from modules.indoor_map import IndoorMap
from modules.live_localizer import LiveCameraLocalizer, LiveLocalizationConfig
from modules.ocr import BaseOCRBackend, OCRBox
from modules.realtime_nav import RealtimeNavigationController
from modules.slam.base import BaseMapper, KeyframeData, MapResult, PointCloudData, PoseResult
from scripts.start_mobile_https import ensure_lan_tls_cert


def _qr_rgb(payload: str, size: int = 240) -> np.ndarray:
    enc = cv2.QRCodeEncoder.create()
    mat = enc.encode(payload)
    mat_u8 = np.where(mat > 0, 255, 0).astype(np.uint8)
    scaled = cv2.resize(mat_u8, (size, size), interpolation=cv2.INTER_NEAREST)
    padded = cv2.copyMakeBorder(scaled, 32, 32, 32, 32, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(padded, cv2.COLOR_GRAY2RGB)


class _StrongPoseStubMapper(BaseMapper):
    name = "stub"

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        return True, "ok"

    def build_map(self, video_path, work_dir, intrinsics=None, progress_cb=None, cancel_event=None) -> MapResult:
        raise NotImplementedError

    def localize(self, frame_rgb, map_result, intrinsics=None) -> PoseResult:
        return PoseResult(
            localized=True,
            position_xyz=np.array([0.5, 0.0, 1.4], dtype=np.float64),
            heading_deg=0.0,
            confidence=0.90,
            inliers=40,
            good_matches=55,
            reason="strong PnP hit",
        )


class _SpyOCR(BaseOCRBackend):
    name = "spy_ocr"

    def __init__(self) -> None:
        self.calls = 0

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        return True, "ok"

    def detect(self, image_rgb: np.ndarray) -> list[OCRBox]:
        self.calls += 1
        return []


class MobileAndDeadReckoningTests(unittest.TestCase):
    def test_accelerometer_step_detector_and_dead_reckoning_anchor(self) -> None:
        detector = AccelerometerStepDetector(threshold_mps2=1.4, min_step_interval_s=0.30)
        # 5 simulated walking strides (~0.5s apart)
        samples = [
            (0.0, 0.0, 9.81, 0.0),
            (0.2, 0.3, 12.2, 0.5),
            (0.0, 0.0, 9.7, 0.7),
            (0.1, 0.2, 12.5, 1.0),
            (0.0, 0.0, 9.6, 1.2),
            (0.2, 0.1, 12.1, 1.5),
            (0.0, 0.0, 9.8, 1.7),
        ]
        for ax, ay, az, ts in samples:
            detector.update(ax, ay, az, ts)
        self.assertEqual(detector.total_steps, 3)

        dr = StepDeadReckoning(stride_length_m=0.80)
        dr.set_visual_anchor((0.0, 0.0), heading_deg=0.0)
        snap = dr.advance_steps(steps=5, heading_deg=0.0)
        self.assertEqual(snap.pos_xy, (4.0, 0.0))
        self.assertEqual(snap.unanchored_steps, 5)
        self.assertGreater(snap.estimated_drift_m, 0.0)

        # Visual anchor resets drift
        reset_snap = dr.set_visual_anchor((4.2, 0.1), heading_deg=90.0)
        self.assertEqual(reset_snap.unanchored_steps, 0)
        self.assertEqual(reset_snap.estimated_drift_m, 0.0)

    def test_realtime_nav_bridges_blank_wall_via_step_dead_reckoning(self) -> None:
        imap = IndoorMap(name="Mobile Hall", is_scale_calibrated=True)
        imap.add_location("s", "Entrance", floor="Ground", category="Entrance / Exit", x=0.0, y=0.0, qr_code="MOB:S")
        imap.add_location("m", "Hall Mid", floor="Ground", category="Corridor", x=3.0, y=0.0)
        imap.add_location("d", "Office 1", floor="Ground", category="Room", x=6.0, y=0.0)
        imap.connect("s", "m", 3.0)
        imap.connect("m", "d", 3.0)

        ctrl = RealtimeNavigationController(indoor_map=imap, destination_id="d", min_loc_interval_s=0.0)
        s0 = ctrl.process_frame(_qr_rgb("MOB:S"), force=True)
        self.assertTrue(s0["localized"])
        self.assertEqual(s0["location_id"], "s")

        # Blank wall frame fails visual localization cleanly
        blank = np.full((240, 320, 3), 220, dtype=np.uint8)
        s_blank = ctrl.process_frame(blank, force=True)
        self.assertFalse(s_blank["localized"])

        # Physical steps move user continuously along corridor to Hall Mid and then Office 1
        s_step1 = ctrl.step_forward(steps=4, heading_deg=0.0, stride_length_m=0.75)
        self.assertTrue(s_step1["localized"])
        self.assertEqual(s_step1["location_id"], "m")
        self.assertEqual(s_step1["route_status"], "on_route")

        s_step2 = ctrl.step_forward(steps=4, heading_deg=0.0, stride_length_m=0.75)
        self.assertEqual(s_step2["location_id"], "d")
        self.assertEqual(s_step2["route_status"], "arrived")

    def test_mobile_constraints_ocr_fallback_skip_and_lan_cert(self) -> None:
        rear = build_mobile_video_constraints("environment")
        front = build_mobile_video_constraints("user")
        self.assertEqual(rear["video"]["facingMode"]["ideal"], "environment")
        self.assertEqual(front["video"]["facingMode"]["ideal"], "user")
        self.assertIn("iceServers", get_webrtc_rtc_configuration())
        self.assertIn("DeviceOrientationEvent", render_mobile_sensor_hud_html())

        # ocr_fallback_only=True skips slow OCR when PnP hits strongly
        intr = CameraIntrinsics(width=320, height=240, fx=280.0, fy=280.0, cx=160.0, cy=120.0)
        mres = MapResult(
            engine="stub",
            intrinsics=intr,
            keyframes=[
                KeyframeData(
                    keyframe_id="kf_0",
                    frame_idx=0,
                    timestamp_s=0.0,
                    image_path="none",
                    width=320,
                    height=240,
                    rotation_cw=np.eye(3),
                    translation_cw=np.zeros(3),
                    position_xyz=np.array([0.0, 0.0, 1.4]),
                    heading_deg=0.0,
                    keypoints_xy=np.zeros((0, 2), dtype=np.float32),
                    descriptors=None,
                    kp_to_point3d=np.zeros((0,), dtype=np.int32),
                )
            ],
            point_cloud=PointCloudData(xyz=np.array([[1.0, 0.0, 1.4]]), rgb=np.array([[200, 200, 200]])),
        )
        spy = _SpyOCR()
        loc = LiveCameraLocalizer(
            mapper=_StrongPoseStubMapper(),
            ocr_backend=spy,
            config=LiveLocalizationConfig(ocr_fallback_only=True),
        )
        textured = np.random.default_rng(1).integers(20, 230, size=(240, 320, 3), dtype=np.uint8)
        out = loc.localize_frame(textured, mres)
        self.assertTrue(out["localized"])
        self.assertEqual(spy.calls, 0)

        # LAN TLS certificate generation
        with tempfile.TemporaryDirectory() as tmp:
            cert, key = ensure_lan_tls_cert(Path(tmp), "192.168.1.50")
            self.assertTrue(cert.exists())
            self.assertTrue(key.exists())
            self.assertIn("BEGIN CERTIFICATE", cert.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
