"""Shared frame analysis pipeline and runtime dependency diagnostics."""

from __future__ import annotations

import hashlib
import importlib.util
import time
from typing import Any

import numpy as np

from config import CONFIG
from modules import depth_estimation, detection, free_space, navigation, pathfinding, segmentation

COCO_CLASSES: list[str] = """person
bicycle
car
motorcycle
airplane
bus
train
truck
boat
traffic light
fire hydrant
stop sign
parking meter
bench
bird
cat
dog
horse
sheep
cow
elephant
bear
zebra
giraffe
backpack
umbrella
handbag
tie
suitcase
frisbee
skis
snowboard
sports ball
kite
baseball bat
baseball glove
skateboard
surfboard
tennis racket
bottle
wine glass
cup
fork
knife
spoon
bowl
banana
apple
sandwich
orange
broccoli
carrot
hot dog
pizza
donut
cake
chair
couch
potted plant
bed
dining table
toilet
tv
laptop
mouse
remote
keyboard
cell phone
microwave
oven
toaster
sink
refrigerator
book
clock
vase
scissors
teddy bear
hair drier
toothbrush""".splitlines()

DEFAULT_OBSTACLE_CLASSES: list[str] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "chair",
    "bench",
    "dog",
    "stop sign",
    "traffic light",
]


def check_runtime_capabilities() -> dict[str, Any]:
    """Inspect installed optional vision/live dependencies and compute device."""
    has_cv2 = importlib.util.find_spec("cv2") is not None
    has_ultralytics = importlib.util.find_spec("ultralytics") is not None
    has_transformers = importlib.util.find_spec("transformers") is not None
    has_torch = importlib.util.find_spec("torch") is not None
    has_webrtc = importlib.util.find_spec("streamlit_webrtc") is not None and importlib.util.find_spec("av") is not None
    has_pycolmap = importlib.util.find_spec("pycolmap") is not None
    has_easyocr = importlib.util.find_spec("easyocr") is not None
    has_paddleocr = importlib.util.find_spec("paddleocr") is not None

    cuda_available = False
    if has_torch:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False

    return {
        "opencv_orb": has_cv2,
        "pycolmap": has_pycolmap,
        "ocr_easyocr": has_easyocr,
        "ocr_paddleocr": has_paddleocr,
        "yolo": has_ultralytics,
        "segmentation": has_torch and has_transformers,
        "depth": has_torch and has_transformers,
        "webrtc": has_webrtc,
        "cuda": cuda_available,
        "device": "CUDA GPU" if cuda_available else "CPU",
    }


def analyze_local_frame(
    frame_rgb: np.ndarray,
    goal_cell: tuple[int, int] | None = None,
    use_detection: bool = True,
    confidence: float = CONFIG.default_confidence,
    selected_classes: list[str] | None = None,
    model_name: str = CONFIG.yolo_model,
    use_segmentation: bool = False,
    use_depth: bool = False,
    grid_rows: int = CONFIG.grid_rows,
    grid_cols: int = CONFIG.grid_cols,
    algorithm: str = "A*",
    diagonal: bool = True,
) -> dict[str, Any]:
    """Run local obstacle detection, optional depth/segmentation, free-space grid, and grid pathfinding."""
    started = time.perf_counter()
    warnings: list[str] = []
    det_result: dict[str, Any] = {"detections": [], "counts": {}, "total": 0, "model": "disabled"}
    seg_result = None
    depth_result = None

    if use_detection:
        try:
            det_result = detection.detect_objects(frame_rgb, confidence, selected_classes, model_name)
        except RuntimeError as exc:
            warnings.append(str(exc))

    if use_segmentation:
        try:
            seg_result = segmentation.segment_image(frame_rgb)
        except RuntimeError as exc:
            warnings.append(str(exc))

    if use_depth:
        try:
            depth_result = depth_estimation.estimate_relative_depth(frame_rgb)
        except RuntimeError as exc:
            warnings.append(str(exc))

    free = free_space.build_free_space(frame_rgb.shape, det_result["detections"], seg_result, grid_rows, grid_cols)
    grid = free["occupancy"]
    start = free_space.nearest_free_cell(grid, (grid_rows - 2, grid_cols // 2))
    desired_goal = goal_cell if goal_cell is not None else (0, grid_cols // 2)
    goal = free_space.nearest_free_cell(grid, desired_goal)

    route: list[tuple[int, int]] = []
    dijkstra_path: list[tuple[int, int]] = []
    if start is not None and goal is not None:
        if algorithm == "A*":
            route = pathfinding.astar(grid, start, goal, diagonal)
            dijkstra_path = pathfinding.dijkstra(grid, start, goal, diagonal)
        else:
            dijkstra_path = pathfinding.dijkstra(grid, start, goal, diagonal)
            route = dijkstra_path

    if start is None:
        warnings.append("No free starting cell was found in the near-camera area.")
    if goal is None:
        warnings.append("No free destination cell was found near the selected target.")

    nav_status = navigation.navigation_status(route, det_result["detections"])
    nav_steps = navigation.instructions_from_path(route)
    safety = navigation.assess_local_obstacle_safety(route, det_result["detections"], depth_result)
    for warn in safety["warnings"]:
        if warn not in warnings:
            warnings.append(warn)

    elapsed = time.perf_counter() - started
    return {
        "frame": frame_rgb,
        "detections": det_result,
        "segmentation": seg_result,
        "depth": depth_result,
        "free_space": free,
        "start": start,
        "goal": goal,
        "path": route,
        "steps": nav_steps,
        "status": nav_status,
        "safety": safety,
        "warnings": warnings,
        "elapsed": elapsed,
        "fps": 1.0 / max(elapsed, 1e-6),
        "dijkstra_path": dijkstra_path,
        "algorithm": algorithm,
        "frame_key": hashlib.sha1(frame_rgb.tobytes()).hexdigest(),
    }
