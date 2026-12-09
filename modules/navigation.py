from __future__ import annotations

import math
from typing import Any

import numpy as np


def instructions_from_path(path, occupancy=None):
    """Turn a grid path into short, relative camera-view instructions."""
    if not path:
        return ["Path blocked", "Stop"]
    if len(path) == 1:
        return ["Destination reached", "Stop"]
    result = []
    last_heading = None
    for a, b in zip(path, path[1:]):
        heading = (b[0] - a[0], b[1] - a[1])
        if last_heading is None:
            result.append("Move forward")
        else:
            cross = last_heading[1] * heading[0] - last_heading[0] * heading[1]
            dot = last_heading[0] * heading[0] + last_heading[1] * heading[1]
            angle = math.degrees(math.atan2(cross, dot))
            if angle < -25:
                result.append("Turn left")
            elif angle > 25:
                result.append("Turn right")
            elif abs(angle) > 12:
                result.append("Adjust course")
        last_heading = heading
    compact = []
    for instruction in result:
        if not compact or compact[-1] != instruction:
            compact.append(instruction)
    compact.append("Destination reached")
    return compact


def navigation_status(path, detections=None):
    if not path:
        return {"status": "Path blocked", "alert": "No safe route was found. Change the destination or camera view."}
    if len(path) == 1:
        return {"status": "Destination reached", "alert": "Destination cell reached."}
    detections = detections or []
    blockers = [d for d in detections if d.get("obstacle") and d.get("confidence", 0) >= 0.35]
    if blockers:
        return {
            "status": "Route available",
            "alert": f"{len(blockers)} potential obstacle(s) detected in the frame; their nearby grid cells are conservatively blocked.",
        }
    return {"status": "Route available", "alert": "No configured obstacle classes were detected in this frame."}


def assess_local_obstacle_safety(
    path: list[tuple[int, int]],
    detections: list[dict[str, Any]] | None = None,
    depth_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize local image-plane obstacle warnings separately from building-level routing."""
    detections = detections or []
    status_info = navigation_status(path, detections)
    warnings: list[str] = []
    close_objects: list[str] = []

    if not path:
        warnings.append("Local forward corridor appears blocked in this camera view.")

    obstacle_items = [d for d in detections if d.get("obstacle") and float(d.get("confidence", 0.0)) >= 0.35]
    if obstacle_items:
        names = sorted({str(d.get("class_name", "obstacle")) for d in obstacle_items})
        warnings.append(f"Detected potential obstacle(s) ahead: {', '.join(names)}.")

    if depth_result is not None and "proximity" in depth_result:
        near = depth_result["proximity"]
        for obj in detections:
            x1, y1, x2, y2 = [int(v) for v in obj["box"]]
            roi = near[max(0, y1) : max(y1 + 1, y2), max(0, x1) : max(x1 + 1, x2)]
            if roi.size and float(np.median(roi)) >= 0.78:
                close_objects.append(str(obj.get("class_name", "object")))
        if close_objects:
            warnings.append(
                "Relative depth suggests nearby obstacle(s): "
                + ", ".join(sorted(set(close_objects)))
                + " (relative proximity only, not metres)."
            )

    severity = "danger" if not path else ("warning" if warnings else "clear")
    return {
        "severity": severity,
        "status": status_info["status"],
        "alert": status_info["alert"],
        "warnings": warnings,
        "close_objects": sorted(set(close_objects)),
        "obstacle_count": len(obstacle_items),
    }
