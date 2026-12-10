from pathlib import Path
import tempfile
import unittest

import cv2
import matplotlib.pyplot as plt

from modules.localization import ORBVisualLocalizer, build_reference_records
from modules.pipeline import analyze_local_frame
from modules.storage import StorageManager
from modules.visualization import indoor_map_figure
from tests.test_localization import _make_textured_scene


class StorageAndIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.db_path = root / "test_nav.db"
        self.images_dir = root / "images"
        self.features_dir = root / "features"
        self.storage = StorageManager(self.db_path, self.images_dir, self.features_dir)
        self.localizer = ORBVisualLocalizer()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_persistence_across_restart_and_end_to_end_workflow(self):
        # 1. Register a non-classroom environment (e.g., Airport)
        env = self.storage.create_environment("Metro Airport T1", "Airport", "International departures")
        env_id = env["environment_id"]

        # 2. Register locations
        checkin = self.storage.add_location(env_id, "Check-in Hall", floor="1", category="Lobby / Atrium", x=0, y=0)
        security = self.storage.add_location(env_id, "Security Checkpoint", floor="1", category="Junction", x=12, y=0)
        gate_a = self.storage.add_location(env_id, "Gate A1", floor="2", category="Gate / Platform", x=24, y=6)
        lounge = self.storage.add_location(env_id, "Sky Lounge", floor="2", category="Room", x=12, y=10)

        # 3. Register reference images (multiple angles)
        img_checkin = _make_textured_scene(11)
        img_security = _make_textured_scene(22)
        img_lounge = _make_textured_scene(33)

        for loc, img, angle in [
            (checkin, img_checkin, "Entrance"),
            (security, img_security, "Queue View"),
            (lounge, img_lounge, "Reception"),
        ]:
            bundle = self.localizer.extract_features(img)
            self.storage.add_reference_image(
                loc["location_id"],
                img,
                angle_label=angle,
                quality_score=bundle.quality.quality_score,
                keypoint_count=bundle.keypoint_count,
                descriptors=bundle.descriptors,
                keypoints_xy=bundle.keypoints_xy,
            )

        # 4. Connect locations
        self.storage.add_connection(env_id, checkin["location_id"], security["location_id"], 15.0, "corridor")
        self.storage.add_connection(env_id, security["location_id"], gate_a["location_id"], 20.0, "escalator")
        self.storage.add_connection(env_id, security["location_id"], lounge["location_id"], 12.0, "elevator")
        self.storage.add_connection(env_id, lounge["location_id"], gate_a["location_id"], 14.0, "corridor")

        # 5. Simulate application restart with a fresh StorageManager on same DB
        restarted_storage = StorageManager(self.db_path, self.images_dir, self.features_dir)
        envs = restarted_storage.list_environments()
        self.assertEqual(len(envs), 1)
        self.assertEqual(envs[0]["building_type"], "Airport")

        indoor_map = restarted_storage.load_indoor_map(env_id)
        refs = build_reference_records(restarted_storage, env_id, self.localizer)
        self.assertEqual(len(refs), 3)

        # 6. Localize from camera-like frame of Check-in Hall and plan route to Gate A1
        mat = cv2.getRotationMatrix2D((240, 180), 5.0, 0.96)
        query_checkin = cv2.warpAffine(img_checkin, mat, (480, 360), borderMode=cv2.BORDER_REFLECT)
        loc_result = self.localizer.localize(query_checkin, refs)
        self.assertTrue(loc_result["localized"])
        self.assertEqual(loc_result["location_id"], checkin["location_id"])

        plan = indoor_map.plan_route(loc_result["location_id"], gate_a["location_id"], algorithm="A*")
        self.assertTrue(plan["found"])
        self.assertEqual(plan["route"], [checkin["location_id"], security["location_id"], gate_a["location_id"]])

        # 7. Simulate user moving off-route to Sky Lounge -> check deviation & rerouting
        loc_lounge = self.localizer.localize(img_lounge, refs)
        self.assertTrue(loc_lounge["localized"])
        dev = indoor_map.check_route_deviation(
            plan["route"], loc_lounge["location_id"], destination_id=gate_a["location_id"]
        )
        self.assertTrue(dev["deviated"])
        self.assertEqual(dev["status"], "rerouted")
        self.assertEqual(dev["plan"]["route"], [lounge["location_id"], gate_a["location_id"]])

        # 8. Record history and render indoor map figure cleanly
        restarted_storage.record_history(
            env_id,
            event_type="reroute",
            source_id=lounge["location_id"],
            destination_id=gate_a["location_id"],
            predicted_location_id=loc_lounge["location_id"],
            confidence=loc_lounge["confidence"],
            status=dev["status"],
            details=dev["message"],
        )
        self.assertEqual(len(restarted_storage.list_history(env_id)), 1)
        fig = indoor_map_figure(
            indoor_map,
            primary_route=dev["plan"]["route"],
            current_location_id=lounge["location_id"],
            destination_id=gate_a["location_id"],
        )
        plt.close(fig)

        # 9. Verify local obstacle avoidance pipeline works alongside graph navigation
        local_res = analyze_local_frame(query_checkin, use_detection=False, grid_rows=16, grid_cols=24)
        self.assertIn("safety", local_res)
        self.assertEqual(local_res["detections"]["model"], "disabled")

    def test_json_export_import_and_corrupted_db_recovery(self):
        env = self.storage.create_environment("City Mall", "Shopping Mall")
        a = self.storage.add_location(env["environment_id"], "Atrium", floor="G", category="Lobby / Atrium")
        b = self.storage.add_location(env["environment_id"], "Food Court", floor="2", category="Other")
        self.storage.add_connection(env["environment_id"], a["location_id"], b["location_id"], 25.0, "escalator")

        exported = self.storage.export_environment_json(env["environment_id"])
        imported = self.storage.import_environment_json(exported, new_name="City Mall Copy")
        self.assertEqual(imported["name"], "City Mall Copy")
        imp_map = self.storage.load_indoor_map(imported["environment_id"])
        self.assertEqual(len(imp_map.locations), 2)
        self.assertEqual(len(imp_map.find_route(*list(imp_map.locations.keys()))), 2)

        # Simulate corrupted DB file -> StorageManager recovers cleanly without crashing
        corrupt_db = Path(self.tmp.name) / "corrupt.db"
        corrupt_db.write_text("NOT A SQLITE DATABASE", encoding="utf-8")
        recovered = StorageManager(corrupt_db, self.images_dir / "r", self.features_dir / "r")
        self.assertEqual(recovered.list_environments(), [])

    def test_missing_cached_features_recomputed_safely(self):
        env = self.storage.create_environment("Museum", "Museum")
        loc = self.storage.add_location(env["environment_id"], "Gallery 1")
        img = _make_textured_scene(77)
        bundle = self.localizer.extract_features(img)
        rec = self.storage.add_reference_image(
            loc["location_id"],
            img,
            descriptors=bundle.descriptors,
            keypoints_xy=bundle.keypoints_xy,
        )
        # Delete cached .npz file to verify recomputation from PNG on disk
        Path(rec["descriptor_path"]).unlink(missing_ok=True)
        refs = build_reference_records(self.storage, env["environment_id"], self.localizer)
        self.assertEqual(len(refs), 1)
        self.assertIsNotNone(refs[0]["descriptors"])


if __name__ == "__main__":
    unittest.main()
