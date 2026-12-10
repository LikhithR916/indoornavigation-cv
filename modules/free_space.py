from __future__ import annotations

import numpy as np


def masks_to_occupancy(walkable_mask, blocked_mask, rows: int, cols: int, walkable_threshold: float = 0.22):
    """Convert same-size 2D boolean masks to a coarse 0-free/1-blocked grid."""
    walk_arr = np.asarray(walkable_mask, dtype=bool)
    block_arr = np.asarray(blocked_mask, dtype=bool)
    height = walk_arr.shape[0] if walk_arr.ndim >= 2 else 0
    width = walk_arr.shape[1] if walk_arr.ndim >= 2 else 0
    grid = [[1 for _ in range(cols)] for _ in range(rows)]
    if height == 0 or width == 0 or rows <= 0 or cols <= 0:
        return grid
    for gr in range(rows):
        y0 = gr * height // rows
        y1 = min(height, max((gr + 1) * height // rows, y0 + 1))
        for gc in range(cols):
            x0 = gc * width // cols
            x1 = min(width, max((gc + 1) * width // cols, x0 + 1))
            area = max(1, (y1 - y0) * (x1 - x0))
            walkable = int(walk_arr[y0:y1, x0:x1].sum())
            blocked = int(block_arr[y0:y1, x0:x1].sum())
            if walkable / area >= walkable_threshold and blocked / area < 0.08:
                grid[gr][gc] = 0
    return grid


def nearest_free_cell(grid, desired):
    rows, cols = len(grid), len(grid[0]) if grid else 0
    if not rows or not cols:
        return None
    r, c = int(desired[0]), int(desired[1])
    if 0 <= r < rows and 0 <= c < cols and grid[r][c] == 0:
        return r, c
    candidates = [(abs(rr - r) + abs(cc - c), rr, cc) for rr in range(rows) for cc in range(cols) if grid[rr][cc] == 0]
    if not candidates:
        return None
    _, rr, cc = min(candidates)
    return rr, cc


def _heuristic_walkable(shape):
    import cv2

    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    polygon = np.array(
        [
            [
                [int(0.43 * w), int(0.42 * h)],
                [int(0.57 * w), int(0.42 * h)],
                [int(0.94 * w), int(0.99 * h)],
                [int(0.06 * w), int(0.99 * h)],
            ]
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, polygon, 1)
    return mask.astype(bool)


def build_free_space(image_shape, detections, segmentation=None, grid_rows=36, grid_cols=48):
    """Use semantic walkable pixels when available; otherwise return an explicitly labeled conservative ROI."""
    import cv2

    h, w = int(image_shape[0]), int(image_shape[1])
    source = "semantic segmentation"
    walkable = None
    if segmentation is not None:
        ids = {
            class_id
            for class_id, name in segmentation["id2label"].items()
            if any(term in name.lower() for term in ("road", "sidewalk", "floor", "path", "pavement"))
        }
        if ids:
            walkable = np.isin(segmentation["class_map"], list(ids))
    if walkable is None or int(walkable.sum()) < max(100, int(h * w * 0.01)):
        walkable = _heuristic_walkable((h, w))
        source = "conservative central corridor (heuristic fallback)"

    obstacles = np.zeros((h, w), dtype=np.uint8)
    for item in detections:
        if not item.get("obstacle", False):
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in item["box"]]
        vertical_position = min(1.0, max(0.0, ((y1 + y2) * 0.5) / max(h, 1)))
        pad = max(5, int(0.015 * max(h, w) + 0.07 * h * vertical_position**2))
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(w - 1, x2 + pad), min(h - 1, y2 + pad)
        cv2.rectangle(obstacles, (x1, y1), (x2, y2), 1, thickness=-1)
    radius = max(3, int(min(h, w) * 0.018))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    obstacles = cv2.dilate(obstacles, kernel)
    blocked = np.logical_or(~walkable, obstacles.astype(bool))
    grid = masks_to_occupancy(walkable, blocked, grid_rows, grid_cols)
    return {
        "walkable_mask": walkable,
        "blocked_mask": blocked,
        "occupancy": grid,
        "source": source,
        "blocked_cells": sum(cell for row in grid for cell in row),
    }
