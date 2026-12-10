"""Benchmark live 6-DoF localization on held-out video frames against a built SLAM map."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.live_localizer import LiveCameraLocalizer  # noqa: E402
from modules.storage import StorageManager  # noqa: E402


def benchmark_held_out_manifest(
    storage: StorageManager,
    environment_id: str,
    map_id: str,
    manifest_path: Path,
) -> dict[str, object]:
    """Evaluate top-1/top-3 node accuracy, median position error, FP/rejection rate, and CPU latency.

    Manifest JSON format:
    [
      {"image_path": "path/to/heldout_frame.jpg", "true_node_id": "node_1", "true_xyz": [x, y, z], "is_outside_map": false}
    ]
    """
    samples = json.loads(manifest_path.read_text(encoding="utf-8"))
    map_result = storage.load_slam_map_result(map_id)
    indoor_map = storage.load_indoor_map(environment_id)
    ocr_records = storage.list_ocr_detections(environment_id, map_id=map_id)

    localizer = LiveCameraLocalizer()

    in_map_total = 0
    out_map_total = 0
    top1_hits = 0
    top3_hits = 0
    rejected_in_map = 0
    false_positives = 0
    pos_errors: list[float] = []
    latencies_ms: list[float] = []

    for item in samples:
        bgr = cv2.imread(str(item["image_path"]), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = localizer.localize_frame(
            rgb,
            map_result,
            indoor_map=indoor_map,
            ocr_records=ocr_records,
            apply_smoothing=False,
        )
        latencies_ms.append(float(res["latency_ms"]))
        outside = bool(item.get("is_outside_map", False))

        if outside:
            out_map_total += 1
            if res["localized"]:
                false_positives += 1
            continue

        in_map_total += 1
        if not res["localized"]:
            rejected_in_map += 1
            continue

        true_node = str(item.get("true_node_id", ""))
        if true_node and res["nearest_node_id"] == true_node:
            top1_hits += 1
        cand_nodes = [c.get("node_id") for c in res.get("candidates", [])[:3]]
        if true_node and (res["nearest_node_id"] == true_node or true_node in cand_nodes):
            top3_hits += 1

        if item.get("true_xyz") is not None and res["position_xyz"] is not None:
            err = float(np.linalg.norm(np.asarray(res["position_xyz"])[:2] - np.asarray(item["true_xyz"])[:2]))
            pos_errors.append(err)

    return {
        "in_map_samples": in_map_total,
        "out_of_map_samples": out_map_total,
        "top1_accuracy": round(top1_hits / max(in_map_total, 1), 4) if in_map_total else None,
        "top3_accuracy": round(top3_hits / max(in_map_total, 1), 4) if in_map_total else None,
        "rejection_rate_in_map": round(rejected_in_map / max(in_map_total, 1), 4) if in_map_total else None,
        "false_positive_rate_outside": round(false_positives / max(out_map_total, 1), 4) if out_map_total else None,
        "median_position_error": round(float(np.median(pos_errors)), 4) if pos_errors else None,
        "unit": "metres (calibrated)" if map_result.is_scale_calibrated else "relative units (uncalibrated)",
        "median_latency_ms": round(float(np.median(latencies_ms)), 1) if latencies_ms else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark live localization on held-out frames.")
    parser.add_argument("--env-id", required=True)
    parser.add_argument("--map-id", required=True)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()

    storage = StorageManager()
    report = benchmark_held_out_manifest(storage, args.env_id, args.map_id, args.manifest)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
