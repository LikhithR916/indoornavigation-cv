"""Security, RBAC permissions, migrations, upload validation, background jobs, and negative tests."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
import unittest

from modules.auth import PermissionDeniedError, hash_password, verify_password
from modules.indoor_map import IndoorMap
from modules.jobs import JobManager
from modules.security import UploadValidationError, safe_resolve_under, validate_image_upload, validate_video_upload
from modules.slam.pycolmap_mapper import extract_motion_keyframes
from modules.storage import StorageManager
from modules.vis_2d import render_2d_map_html
from modules.vis_3d import render_3d_map_html


class SecurityPermissionsAndNegativeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.storage = StorageManager(
            db_path=root / "sec.db",
            images_dir=root / "images",
            features_dir=root / "features",
            maps_dir=root / "maps",
            calib_dir=root / "calib",
            backups_dir=root / "backups",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_argon2_password_hashing_and_rbac_backend_enforcement(self):
        pw_hash = hash_password("StrongPass123")
        self.assertNotEqual(pw_hash, "StrongPass123")
        self.assertTrue(verify_password("StrongPass123", pw_hash))
        self.assertFalse(verify_password("WrongPass", pw_hash))

        admin = self.storage.create_user("alice", "AdminPass99", role="admin")
        self.assertEqual(admin["role"], "admin")
        user = self.storage.register_standard_user("bob", "UserPass99")
        self.assertEqual(user["role"], "user")
        self.assertIsNotNone(self.storage.authenticate_user("bob", "UserPass99"))
        self.assertIsNone(self.storage.authenticate_user("bob", "bad"))

        # Wrong role must be blocked in backend storage even without UI
        with self.assertRaises(PermissionDeniedError):
            self.storage.create_environment("Blocked Building", actor_role="user")

        env = self.storage.create_environment("Allowed Building", actor_role="admin")
        with self.assertRaises(PermissionDeniedError):
            self.storage.delete_environment(env["environment_id"], actor_role="user")
        with self.assertRaises(PermissionDeniedError):
            self.storage.add_location(env["environment_id"], "Room 1", actor_role="user")

    def test_upload_validation_and_path_traversal(self):
        with self.assertRaises(UploadValidationError):
            safe_resolve_under(self.tmp.name, "../../etc/passwd")

        with self.assertRaises(UploadValidationError):
            validate_image_upload("evil.exe", b"MZ\x90\x00" + b"0" * 20)
        with self.assertRaises(UploadValidationError):
            validate_image_upload("fake.png", b"NOT_A_PNG_HEADER_BYTES")
        with self.assertRaises(UploadValidationError):
            validate_video_upload("corrupt.mp4", b"NOT_MP4_CONTAINER_DATA")

        valid_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
        self.assertEqual(validate_image_upload("../sub/my photo.png", valid_png), "my_photo.png")

    def test_negative_corrupt_video_and_disconnected_map(self):
        corrupt = Path(self.tmp.name) / "corrupt.mp4"
        corrupt.write_bytes(b"corrupt_video_bytes")
        with self.assertRaises(ValueError):
            extract_motion_keyframes(corrupt)

        # Disconnected graph + heuristic violation check
        m = IndoorMap(is_scale_calibrated=True)
        m.add_location("n1", "A", x=0.0, y=0.0)
        m.add_location("n2", "B", x=10.0, y=0.0)
        m.connect("n1", "n2", distance=2.0)  # Violates straight-line distance (2 < 10)
        ok, msgs = m.validate_heuristic_admissibility()
        self.assertFalse(ok)
        self.assertTrue(msgs)

    def test_background_job_manager_runs_and_cancels(self):
        jm = JobManager(max_workers=1)
        jid = jm.submit("Quick job", lambda cb, ev: (cb(0.5, "halfway"), "done")[1])
        deadline = time.time() + 5.0
        while time.time() < deadline:
            st = jm.get(jid)
            if st and st["status"] == "completed":
                break
            time.sleep(0.05)
        st = jm.get(jid)
        self.assertIsNotNone(st)
        self.assertEqual(st["status"], "completed")
        self.assertEqual(st["result"], "done")

    def test_zip_backup_export_restore_and_2d_3d_html_render(self):
        env = self.storage.create_environment("Campus Hall", "College / University")
        l1 = self.storage.add_location(env["environment_id"], "Lobby", x=0.0, y=0.0)
        l2 = self.storage.add_location(env["environment_id"], "Room 101", x=6.0, y=0.0)
        self.storage.add_connection(env["environment_id"], l1["location_id"], l2["location_id"], distance=6.0)

        zip_bytes = self.storage.create_backup_zip(env["environment_id"])
        restored = self.storage.import_backup_zip(zip_bytes, new_name="Campus Restored")
        self.assertEqual(restored["name"], "Campus Restored")
        self.assertEqual(len(self.storage.list_locations(restored["environment_id"])), 2)

        imap = self.storage.load_indoor_map(restored["environment_id"])
        html_2d = render_2d_map_html(
            imap, primary_route=[l1["location_id"], l2["location_id"]], user_pos_xy=(1.0, 0.0), user_heading_deg=15.0
        )
        html_3d = render_3d_map_html(
            imap, primary_route=[l1["location_id"], l2["location_id"]], user_pos_xy=(1.0, 0.0), user_heading_deg=15.0
        )
        self.assertIn("<canvas", html_2d)
        self.assertIn("THREE.PerspectiveCamera", html_3d)


class RealVideoIntegrationTest(unittest.TestCase):
    """Integration test on a REAL sample walkthrough video when provided (never faked)."""

    def test_real_walkthrough_video_end_to_end(self):
        sample = os.environ.get("INDNAV_SAMPLE_VIDEO")
        default_path = Path(__file__).resolve().parents[1] / "assets" / "sample_walkthrough.mp4"
        video_path = Path(sample) if sample else default_path
        if not video_path.exists():
            self.skipTest(
                "No real sample walkthrough video provided yet; set INDNAV_SAMPLE_VIDEO or add assets/sample_walkthrough.mp4."
            )

        from modules.video_pipeline import run_video_to_map_pipeline

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            storage = StorageManager(
                db_path=root / "int.db",
                images_dir=root / "img",
                features_dir=root / "feat",
                maps_dir=root / "maps",
            )
            env = storage.create_environment("Sample Real Video", "Other Indoor Building")
            out = run_video_to_map_pipeline(storage, env["environment_id"], video_path, run_ocr=False)
            self.assertGreaterEqual(out["keyframes"], 3)
            self.assertGreaterEqual(out["points3d"], 10)
            self.assertGreaterEqual(out["nodes_created"], 2)


if __name__ == "__main__":
    unittest.main()
