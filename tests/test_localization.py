import unittest

import cv2
import numpy as np

from modules.localization import LocalizationConfig, ORBVisualLocalizer, assess_image_quality
from modules.visualization import draw_localization_matches


def _make_textured_scene(seed: int, size: tuple[int, int] = (360, 480)) -> np.ndarray:
    """Create a deterministic, feature-rich synthetic indoor scene image for testing ORB matching."""
    rng = np.random.default_rng(seed)
    h, w = size
    img = np.full((h, w, 3), 180, dtype=np.uint8)
    # Background gradient + grid lines
    for y in range(0, h, 30):
        cv2.line(img, (0, y), (w, y), (140, 145, 155), 1)
    for x in range(0, w, 40):
        cv2.line(img, (x, 0), (x, h), (150, 150, 160), 1)
    # Distinct geometric landmarks, markers, and text
    for _ in range(35):
        cx, cy = int(rng.integers(30, w - 30)), int(rng.integers(30, h - 30))
        rad = int(rng.integers(10, 32))
        color = tuple(int(v) for v in rng.integers(20, 230, size=3))
        if rng.random() > 0.5:
            cv2.rectangle(img, (cx - rad, cy - rad), (cx + rad, cy + rad), color, -1)
            cv2.rectangle(img, (cx - rad, cy - rad), (cx + rad, cy + rad), (15, 15, 15), 2)
        else:
            cv2.circle(img, (cx, cy), rad, color, -1)
            cv2.circle(img, (cx, cy), rad, (20, 20, 20), 2)
    cv2.putText(img, f"ZONE-{seed}", (40, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (15, 25, 45), 3, cv2.LINE_AA)
    return img


class LocalizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.localizer = ORBVisualLocalizer(LocalizationConfig())
        self.scene_a = _make_textured_scene(101)
        self.scene_b = _make_textured_scene(202)
        self.scene_c = _make_textured_scene(303)

    def _build_refs(self):
        refs = []
        for loc_id, name, img, angle in [
            ("loc_a", "Atrium", self.scene_a, "Front"),
            ("loc_b", "Gate 5", self.scene_b, "North"),
        ]:
            bundle = self.localizer.extract_features(img)
            refs.append(
                {
                    "image_id": f"img_{loc_id}",
                    "location_id": loc_id,
                    "location_name": name,
                    "floor": "Ground",
                    "angle_label": angle,
                    "file_path": "",
                    "descriptors": bundle.descriptors,
                    "keypoints_xy": bundle.keypoints_xy,
                }
            )
        return refs

    def test_quality_assessment_detects_poor_images(self):
        good_q = assess_image_quality(self.scene_a)
        self.assertTrue(good_q.is_usable)
        self.assertGreater(good_q.quality_score, 0.5)

        blank = np.full((240, 320, 3), 120, dtype=np.uint8)
        blank_q = assess_image_quality(blank)
        self.assertFalse(blank_q.is_usable)
        self.assertTrue(any("contrast" in w.lower() or "sharpness" in w.lower() for w in blank_q.warnings))

        dark = np.clip(self.scene_a.astype(np.int16) - 165, 0, 255).astype(np.uint8)
        dark_q = assess_image_quality(dark)
        self.assertTrue(any("dark" in w.lower() or "lighting" in w.lower() for w in dark_q.warnings))

        blurry = cv2.GaussianBlur(self.scene_a, (35, 35), 12.0)
        blur_q = assess_image_quality(blurry)
        self.assertTrue(any("blurry" in w.lower() or "sharpness" in w.lower() for w in blur_q.warnings))

    def test_localizes_transformed_query_view(self):
        refs = self._build_refs()
        # Slight perspective/rotation + brightness change simulating a camera viewpoint shift
        h, w = self.scene_a.shape[:2]
        mat = cv2.getRotationMatrix2D((w / 2, h / 2), 8.0, 0.94)
        query = cv2.warpAffine(self.scene_a, mat, (w, h), borderMode=cv2.BORDER_REFLECT)
        query = np.clip(query.astype(np.int16) + 18, 0, 255).astype(np.uint8)

        res = self.localizer.localize(query, refs)
        self.assertTrue(res["localized"], msg=f"Expected localization to succeed, got: {res}")
        self.assertEqual(res["location_id"], "loc_a")
        self.assertGreaterEqual(res["confidence"], 0.35)
        self.assertGreaterEqual(res["good_matches"], 12)

        vis = draw_localization_matches(
            query,
            self.scene_a,
            res["query_keypoints_xy"],
            res["best_ref_keypoints_xy"],
            res["best_matched_pairs"],
        )
        self.assertEqual(vis.shape[2], 3)

    def test_rejects_unknown_or_blank_frame(self):
        refs = self._build_refs()
        unknown_res = self.localizer.localize(self.scene_c, refs)
        self.assertFalse(unknown_res["localized"])
        self.assertIsNone(unknown_res["location_id"])

        blank = np.full((240, 320, 3), 90, dtype=np.uint8)
        blank_res = self.localizer.localize(blank, refs)
        self.assertFalse(blank_res["localized"])
        self.assertIsNone(blank_res["location_id"])

    def test_multi_angle_references_supported(self):
        h, w = self.scene_b.shape[:2]
        mat = cv2.getRotationMatrix2D((w / 2, h / 2), 18.0, 0.9)
        angle2 = cv2.warpAffine(self.scene_b, mat, (w, h), borderMode=cv2.BORDER_REFLECT)

        b1 = self.localizer.extract_features(self.scene_a)
        b2 = self.localizer.extract_features(angle2)
        refs = [
            {
                "image_id": "img_1",
                "location_id": "loc_a",
                "location_name": "Atrium",
                "floor": "1",
                "angle_label": "Front",
                "file_path": "",
                "descriptors": b1.descriptors,
                "keypoints_xy": b1.keypoints_xy,
            },
            {
                "image_id": "img_2",
                "location_id": "loc_b",
                "location_name": "Concourse",
                "floor": "1",
                "angle_label": "18 deg",
                "file_path": "",
                "descriptors": b2.descriptors,
                "keypoints_xy": b2.keypoints_xy,
            },
        ]
        res = self.localizer.localize(angle2, refs)
        self.assertTrue(res["localized"])
        self.assertEqual(res["location_id"], "loc_b")
        self.assertEqual(res["best_angle_label"], "18 deg")


if __name__ == "__main__":
    unittest.main()
