import unittest
from modules.detection import filter_detection_records, summarize_detections


class DetectionRecordTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"class_name": "person", "confidence": 0.91, "box": [1, 2, 5, 8]},
            {"class_name": "car", "confidence": 0.42, "box": [0, 0, 4, 4]},
            {"class_name": "cat", "confidence": 0.22, "box": [2, 2, 3, 3]},
        ]

    def test_confidence_filter(self):
        self.assertEqual(len(filter_detection_records(self.records, 0.4)), 2)

    def test_class_filter(self):
        filtered = filter_detection_records(self.records, 0.1, ["car"])
        self.assertEqual([row["class_name"] for row in filtered], ["car"])

    def test_empty_class_filter_returns_no_rows(self):
        self.assertEqual(filter_detection_records(self.records, 0.1, []), [])

    def test_detection_output_summary_shape(self):
        filtered = filter_detection_records(self.records, 0.4)
        summary = summarize_detections(filtered, "test-model")
        self.assertEqual(set(summary), {"detections", "counts", "total", "model"})
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["counts"], {"person": 1, "car": 1})


if __name__ == "__main__":
    unittest.main()
