"""Unit tests for v5 schema migrations, map publishing separation, video metadata tracking, and UI cue helpers."""

from __future__ import annotations

import base64
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from modules.auth import PermissionDeniedError
from modules.camera import decode_base64_rgb
from modules.components.live_camera_ar import live_camera_ar_view
from modules.guidance import format_simple_cue
from modules.indoor_map import IndoorMap
from modules.realtime_nav import RealtimeNavigationController, _project_ar_waypoints
from modules.storage import StorageManager
from modules.vis_2d import render_2d_map_html


class UiUpgradeAndPublishingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.storage = StorageManager(
            db_path=root / "ui_upgrade.db",
            images_dir=root / "images",
            features_dir=root / "features",
            maps_dir=root / "maps",
            calib_dir=root / "calib",
            backups_dir=root / "backups",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_publish_lifecycle_and_user_visibility_separation(self) -> None:
        draft_env = self.storage.create_environment("Draft Annex", "Academic Campus", actor_role="admin")
        pub_env = self.storage.create_environment("Main Hall", "Hospital", is_published=True, actor_role="admin")

        self.assertEqual(draft_env["is_published"], 0)
        self.assertEqual(pub_env["is_published"], 1)

        all_envs = self.storage.list_environments(published_only=False)
        pub_envs = self.storage.list_environments(published_only=True)
        self.assertEqual(len(all_envs), 2)
        self.assertEqual([e["environment_id"] for e in pub_envs], [pub_env["environment_id"]])

        with self.assertRaises(PermissionDeniedError):
            self.storage.publish_environment(draft_env["environment_id"], published=True, actor_role="user")

        updated = self.storage.publish_environment(draft_env["environment_id"], published=True, actor_role="admin")
        self.assertEqual(updated["is_published"], 1)
        self.assertTrue(updated["published_at"])
        self.assertEqual(len(self.storage.list_environments(published_only=True)), 2)

        # Unpublish returns it back to draft state
        reverted = self.storage.publish_environment(draft_env["environment_id"], published=False, actor_role="admin")
        self.assertEqual(reverted["is_published"], 0)
        self.assertEqual(len(self.storage.list_environments(published_only=True)), 1)

    def test_walkthrough_video_tracking_and_admin_stats(self) -> None:
        env = self.storage.create_environment("Science Block", "Campus", is_published=True, actor_role="admin")
        self.storage.add_location(env["environment_id"], "Room 101", x=0.0, y=0.0, actor_role="admin")

        with self.assertRaises(PermissionDeniedError):
            self.storage.record_walkthrough_video(
                env["environment_id"],
                filename="walk.mp4",
                file_path="/tmp/walk.mp4",
                actor_role="user",
            )

        vid = self.storage.record_walkthrough_video(
            env["environment_id"],
            filename="walk.mp4",
            file_path="data/maps/walk.mp4",
            size_mb=4.2,
            duration_s=18.5,
            width=1280,
            height=720,
            fps=30.0,
            status="uploaded",
            actor_role="admin",
        )
        self.assertEqual(vid["status"], "uploaded")

        with self.assertRaises(PermissionDeniedError):
            self.storage.update_walkthrough_video_status(vid["video_id"], "processed", actor_role="user")

        self.storage.update_walkthrough_video_status(vid["video_id"], "processed", actor_role="admin")
        videos = self.storage.list_walkthrough_videos(env["environment_id"])
        self.assertEqual(len(videos), 1)
        self.assertEqual(videos[0]["status"], "processed")

        stats = self.storage.get_admin_overview_stats()
        self.assertEqual(stats["environments"], 1)
        self.assertEqual(stats["published_environments"], 1)
        self.assertEqual(stats["videos_uploaded"], 1)
        self.assertEqual(stats["locations"], 1)

    def test_json_export_import_preserves_publish_flag(self) -> None:
        env = self.storage.create_environment("Library Floor 1", "Library", is_published=True, actor_role="admin")
        self.storage.add_location(env["environment_id"], "Desk A", x=1.0, y=2.0, actor_role="admin")
        exported = self.storage.export_environment_json(env["environment_id"])
        imported = self.storage.import_environment_json(exported, new_name="Library Copy", actor_role="admin")
        self.assertEqual(imported["is_published"], 1)

    def test_simple_cue_and_light_2d_theme_output(self) -> None:
        self.assertEqual(format_simple_cue("Walk 5.0 m to Corridor"), "Move straight")
        self.assertEqual(format_simple_cue("Room 204 is straight ahead"), "Destination ahead")
        self.assertEqual(format_simple_cue("Turn left and walk 3.2 m to Lab 2"), "Turn left")
        self.assertEqual(format_simple_cue("Turn right toward Exit"), "Turn right")
        self.assertEqual(format_simple_cue("Arrive at Room 204"), "You have reached your destination")
        self.assertEqual(format_simple_cue("Walk 1.0 m", status="arrived"), "You have reached your destination")

        imap = IndoorMap(name="BlueWhite", is_scale_calibrated=True)
        imap.add_location("lobby", "Lobby", x=0.0, y=0.0)
        imap.add_location("room_101", "Room 101", x=5.0, y=0.0)
        imap.connect("lobby", "room_101", distance=5.0)
        plan = imap.plan_route("lobby", "room_101", algorithm="A*")
        html = render_2d_map_html(imap, primary_route=plan["route"])
        self.assertIn("#ffffff", html)
        self.assertIn("#1d4ed8", html)

    def test_realtime_anchor_plan_clear_and_ar_pin_hud(self) -> None:
        imap = IndoorMap(name="ARHall", is_scale_calibrated=True)
        imap.add_location("lobby", "Lobby", x=0.0, y=0.0)
        imap.add_location("r128", "Room 128", x=8.0, y=0.0)
        imap.connect("lobby", "r128", distance=8.0)

        ctrl = RealtimeNavigationController(indoor_map=imap, destination_id="r128")
        anch = ctrl.set_anchor_plan("lobby", heading_deg=0.0)
        self.assertEqual(anch["route_status"], "planned")
        self.assertEqual(anch["destination_name"], "Room 128")
        self.assertIsNotNone(anch["plan"])

        blank = np.zeros((320, 480, 3), dtype=np.uint8)
        hud = ctrl.render_hud_frame(blank)
        self.assertEqual(hud.shape, blank.shape)
        # Red pin & cyan AR arrows should be painted onto the upper/lower HUD
        self.assertGreater(int(hud[:, :, 0].max()), 180)
        self.assertGreater(int(hud[:, :, 2].max()), 200)

        cleared = ctrl.clear_navigation()
        self.assertEqual(cleared["route_status"], "idle")
        self.assertIsNone(cleared["plan"])

    def test_base64_frame_decode_and_ar_component_assets(self) -> None:
        arr = np.full((64, 96, 3), 140, dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG")
        data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        decoded = decode_base64_rgb(data_url)
        self.assertEqual(decoded.shape, (64, 96, 3))
        self.assertTrue(callable(live_camera_ar_view))
        index_html = Path(__file__).resolve().parent.parent / "modules/components/live_camera_ar/index.html"
        self.assertTrue(index_html.exists())
        text = index_html.read_text(encoding="utf-8")
        self.assertIn("getUserMedia", text)
        self.assertIn("streamlit:setComponentValue", text)

    def test_floor_plan_editor_and_2d_viewer_controls(self) -> None:
        imap = IndoorMap(name="FloorPlan", is_scale_calibrated=True)
        imap.add_location("ent", "Main Entrance", category="Entrance / Exit", x=0.0, y=0.0)
        imap.add_location("junc", "Central Junction", category="Junction", x=5.0, y=0.0)
        imap.add_location("st", "Stairwell A", category="Stairs", x=5.0, y=5.0)
        imap.add_location("rm", "Room 105", category="Room", x=10.0, y=0.0)
        imap.connect("ent", "junc", distance=5.0)
        imap.connect("junc", "rm", distance=5.0)
        imap.connect("junc", "st", distance=5.0, accessible=False, connection_type="stairs")
        plan = imap.plan_route("ent", "rm", algorithm="A*")
        html = render_2d_map_html(imap, primary_route=plan["route"], user_pos_xy=(2.5, 0.0), user_heading_deg=0.0)
        for token in ("occCanvas", "drawNodeGlyph", "drawArrow", "zFit", "tGrid", "tLabels", "tLandmarks", "tPaths"):
            self.assertIn(token, html)

        editor_html = (Path(__file__).resolve().parent.parent / "modules/components/map_editor/index.html").read_text(
            encoding="utf-8"
        )
        for token in ("bakeOccupancy", "drawNodeGlyph", "drawArrowHead", "modeMove", "modeConnect", "btnFit", "tPaths"):
            self.assertIn(token, editor_html)

    def test_multi_turn_ar_route_projection(self) -> None:
        # L-shaped route: (0,0) -> (5,0) -> (5,6) turning left in +Y
        proj, dest = _project_ar_waypoints(
            [(0.0, 0.0, "Start"), (5.0, 0.0, "Corner"), (5.0, 6.0, "Dest")],
            user_xy=(0.0, 0.0),
            heading_deg=0.0,
            w=640,
            h=480,
        )
        self.assertEqual(len(proj), 3)
        self.assertIsNotNone(dest)
        assert dest is not None
        # Corner is dead center (x ~ 320); destination (5, +6) bends LEFT (< 320)
        self.assertAlmostEqual(proj[1][0], 320.0, delta=1.0)
        self.assertLess(proj[2][0], 200.0)
        self.assertLess(dest[2], 0.0)

        ar_html = (Path(__file__).resolve().parent.parent / "modules/components/live_camera_ar/index.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("projectMultiSegmentPath", ar_html)


if __name__ == "__main__":
    unittest.main()
