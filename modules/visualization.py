from __future__ import annotations

import math
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

PALETTE = [
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
]


def draw_detections(image_rgb, detections):
    image = image_rgb.copy()
    for item in detections:
        x1, y1, x2, y2 = [int(v) for v in item["box"]]
        color = (255, 70, 70) if item.get("obstacle") else (40, 220, 100)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = f"{item['class_name']} {item['confidence']:.2f}"
        cv2.putText(image, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
    return image


def segmentation_overlay(image_rgb, segmentation, alpha=0.45):
    class_map = segmentation["class_map"]
    overlay = np.zeros_like(image_rgb)
    for class_id in np.unique(class_map):
        color = PALETTE[int(class_id) % len(PALETTE)]
        overlay[class_map == class_id] = color
    return cv2.addWeighted(image_rgb, 0.58, overlay, 0.42, 0)


def depth_visualization(depth_result):
    proximity = depth_result["proximity"]
    depth8 = np.uint8(np.clip(proximity, 0, 1) * 255)
    return cv2.cvtColor(cv2.applyColorMap(depth8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)


def free_space_overlay(image_rgb, walkable_mask, blocked_mask, alpha=0.4):
    overlay = image_rgb.copy()
    overlay[walkable_mask] = (overlay[walkable_mask] * 0.6 + np.array([30, 210, 90]) * 0.4).astype(np.uint8)
    overlay[blocked_mask] = (overlay[blocked_mask] * 0.55 + np.array([240, 55, 55]) * 0.45).astype(np.uint8)
    return cv2.addWeighted(image_rgb, 1 - alpha, overlay, alpha, 0)


def draw_navigation_path(image_rgb, occupancy, path, start, goal):
    image = image_rgb.copy()
    h, w = image.shape[:2]
    rows = len(occupancy)
    cols = len(occupancy[0])
    overlay = image.copy()
    cell_h, cell_w = h / rows, w / cols
    for r, row in enumerate(occupancy):
        for c, blocked in enumerate(row):
            if blocked:
                x1, y1 = int(c * cell_w), int(r * cell_h)
                x2, y2 = int((c + 1) * cell_w), int((r + 1) * cell_h)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 70, 70), -1)
    image = cv2.addWeighted(image, 0.72, overlay, 0.28, 0)
    points = [(int((c + 0.5) * cell_w), int((r + 0.5) * cell_h)) for r, c in path]
    if len(points) > 1:
        cv2.polylines(
            image,
            [np.array(points, dtype=np.int32)],
            False,
            (50, 230, 255),
            max(2, int(min(h, w) / 180)),
            cv2.LINE_AA,
        )
    for cell, color, label in [(start, (40, 230, 80), "START"), (goal, (255, 80, 60), "GOAL")]:
        if cell is not None:
            r, c = cell
            pt = (int((c + 0.5) * cell_w), int((r + 0.5) * cell_h))
            cv2.circle(image, pt, max(4, int(min(h, w) / 45)), color, -1)
            cv2.putText(image, label, (pt[0] + 5, pt[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2, cv2.LINE_AA)
    return image


def occupancy_figure(grid, path=None):
    matrix = np.asarray(grid, dtype=np.uint8)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.imshow(matrix, cmap="RdYlGn_r", vmin=0, vmax=1, origin="upper")
    if path:
        rows, cols = zip(*path)
        ax.plot(cols, rows, color="#38bdf8", linewidth=2.2)
    ax.set_title("Local occupancy grid (green = free, red = blocked)", color="#e2e8f0")
    ax.set_xlabel("Grid column", color="#cbd5e1")
    ax.set_ylabel("Grid row", color="#cbd5e1")
    ax.tick_params(colors="#94a3b8")
    fig.tight_layout()
    return fig


def _resize_to_max_dim(image_rgb: np.ndarray, max_dim: int = 800) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_dim or max_dim <= 0:
        return image_rgb
    scale = max_dim / float(longest)
    return cv2.resize(
        image_rgb,
        (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def draw_localization_matches(
    query_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    query_kps: np.ndarray | None,
    ref_kps: np.ndarray | None,
    matched_pairs: list[tuple[int, int, float]],
    max_dim: int = 800,
    max_draw: int = 35,
) -> np.ndarray:
    """Render side-by-side matched ORB keypoints between query frame and matched reference image."""
    q_vis = _resize_to_max_dim(query_rgb, max_dim)
    r_vis = _resize_to_max_dim(ref_rgb, max_dim)

    qh, qw = q_vis.shape[:2]
    rh, rw = r_vis.shape[:2]
    canvas_h = max(qh, rh)
    canvas = np.zeros((canvas_h, qw + rw, 3), dtype=np.uint8)
    canvas[:qh, :qw] = q_vis
    canvas[:rh, qw : qw + rw] = r_vis

    if query_kps is not None and ref_kps is not None and matched_pairs:
        for idx, (qi, ri, _) in enumerate(matched_pairs[:max_draw]):
            if qi >= len(query_kps) or ri >= len(ref_kps):
                continue
            x1, y1 = int(round(query_kps[qi][0])), int(round(query_kps[qi][1]))
            x2, y2 = int(round(ref_kps[ri][0])) + qw, int(round(ref_kps[ri][1]))
            color = PALETTE[idx % len(PALETTE)]
            cv2.circle(canvas, (x1, y1), 4, color, -1)
            cv2.circle(canvas, (x2, y2), 4, color, -1)
            cv2.line(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

    cv2.putText(canvas, "Query Frame", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (56, 189, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Best Reference", (qw + 12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (74, 222, 128), 2, cv2.LINE_AA)
    return canvas


def _compute_layout(indoor_map) -> dict[str, tuple[float, float]]:
    """Use stored coordinates when all/most nodes have them; otherwise compute a clean deterministic layout."""
    loc_ids = list(indoor_map.locations.keys())
    if not loc_ids:
        return {}

    coords: dict[str, tuple[float, float]] = {}
    missing: list[str] = []
    for loc_id in loc_ids:
        loc = indoor_map.locations[loc_id]
        if loc.get("x") is not None and loc.get("y") is not None:
            coords[loc_id] = (float(loc["x"]), float(loc["y"]))
        else:
            missing.append(loc_id)

    if not missing:
        return coords

    # Deterministic circular + spring relaxation layout for nodes missing coordinates
    n = len(loc_ids)
    pos: dict[str, np.ndarray] = {}
    radius = max(10.0, n * 2.5)
    for idx, loc_id in enumerate(loc_ids):
        if loc_id in coords:
            pos[loc_id] = np.array(coords[loc_id], dtype=float)
        else:
            angle = 2.0 * math.pi * idx / max(1, n)
            pos[loc_id] = np.array([radius * math.cos(angle), radius * math.sin(angle)], dtype=float)

    if len(loc_ids) > 1:
        k_area = max(12.0, radius * 1.1)
        for _ in range(45):
            disp = {lid: np.zeros(2, dtype=float) for lid in loc_ids}
            for i, u in enumerate(loc_ids):
                for v in loc_ids[i + 1 :]:
                    delta = pos[u] - pos[v]
                    dist = max(0.25, float(np.linalg.norm(delta)))
                    force = (k_area * k_area) / (dist * dist) * (delta / dist) * 0.12
                    disp[u] += force
                    disp[v] -= force
            for u, neighbors in indoor_map.connections.items():
                for v, w in neighbors.items():
                    if u >= v:
                        continue
                    delta = pos[v] - pos[u]
                    dist = max(0.25, float(np.linalg.norm(delta)))
                    target = max(4.0, min(25.0, float(w)))
                    pull = (dist - target) * 0.18 * (delta / dist)
                    disp[u] += pull
                    disp[v] -= pull
            for lid in missing:
                step = np.clip(disp[lid], -2.5, 2.5)
                pos[lid] = pos[lid] + step

    return {lid: (float(pos[lid][0]), float(pos[lid][1])) for lid in loc_ids}


def indoor_map_figure(
    indoor_map,
    primary_route: list[str] | None = None,
    alternative_routes: list[list[str]] | None = None,
    current_location_id: str | None = None,
    destination_id: str | None = None,
    title: str | None = None,
):
    """Render an indoor map graph showing locations, connections, distances, and active routes."""
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#0f172a")

    pos = _compute_layout(indoor_map)
    if not pos:
        ax.text(0.5, 0.5, "No locations registered in this environment yet.", color="#94a3b8", ha="center", va="center")
        ax.set_axis_off()
        return fig

    route_edges: set[tuple[str, str]] = set()
    if primary_route and len(primary_route) > 1:
        for u, v in zip(primary_route, primary_route[1:]):
            route_edges.add((u, v))
            route_edges.add((v, u))

    alt_edges: set[tuple[str, str]] = set()
    for alt in alternative_routes or []:
        for u, v in zip(alt, alt[1:]):
            if (u, v) not in route_edges:
                alt_edges.add((u, v))
                alt_edges.add((v, u))

    drawn_pairs: set[tuple[str, str]] = set()
    for (u, v), detail in indoor_map.edge_details.items():
        pair = (min(u, v), max(u, v))
        bidir = bool(detail.get("bidirectional", True))
        if bidir and pair in drawn_pairs:
            continue
        drawn_pairs.add(pair)

        x1, y1 = pos[u]
        x2, y2 = pos[v]
        is_primary = (u, v) in route_edges
        is_alt = (u, v) in alt_edges

        if is_primary:
            color, lw, ls, zorder = "#38bdf8", 3.6, "-", 4
        elif is_alt:
            color, lw, ls, zorder = "#f59e0b", 2.2, "--", 3
        else:
            color = "#475569" if detail.get("accessible", True) else "#94a3b8"
            lw = 1.5
            ls = "-" if detail.get("accessible", True) else ":"
            zorder = 1

        if bidir:
            ax.plot([x1, x2], [y1, y2], color=color, linewidth=lw, linestyle=ls, zorder=zorder, alpha=0.92)
        else:
            ax.annotate(
                "",
                xy=(x2, y2),
                xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=color, lw=lw, ls=ls, shrinkA=12, shrinkB=12),
                zorder=zorder,
            )

        mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        edge_label = f"{detail['distance']:.1f} ({detail['connection_type']})"
        ax.text(
            mx,
            my,
            edge_label,
            fontsize=7.5,
            color="#e2e8f0" if is_primary else "#94a3b8",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#0f172a", edgecolor="none", alpha=0.8),
            zorder=5,
        )

    route_set = set(primary_route or [])
    for loc_id, (x, y) in pos.items():
        loc = indoor_map.locations[loc_id]
        if loc_id == current_location_id:
            node_color, edge_color, size = "#22c55e", "#dcfce7", 290
        elif loc_id == destination_id:
            node_color, edge_color, size = "#f43f5e", "#ffe4e6", 290
        elif loc_id in route_set:
            node_color, edge_color, size = "#0284c7", "#bae6fd", 230
        else:
            node_color, edge_color, size = "#1e293b", "#64748b", 180

        ax.scatter([x], [y], s=size, c=node_color, edgecolors=edge_color, linewidths=2.0, zorder=6)
        label = f"{loc['name']}\n[{loc.get('floor', 'Ground')}]"
        ax.text(
            x,
            y,
            f"  {label}",
            fontsize=8.5,
            fontweight="bold" if loc_id in {current_location_id, destination_id} else "normal",
            color="#f8fafc",
            va="bottom",
            ha="left",
            zorder=7,
        )

    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    pad_x = max(2.5, (max(xs) - min(xs)) * 0.18)
    pad_y = max(2.5, (max(ys) - min(ys)) * 0.18)
    ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
    ax.set_ylim(min(ys) - pad_y, max(ys) + pad_y)
    ax.grid(True, linestyle="--", alpha=0.18, color="#64748b")
    ax.tick_params(colors="#64748b", labelsize=8)
    ax.set_title(title or f"{indoor_map.name} ({indoor_map.building_type})", color="#f1f5f9", fontsize=11, pad=10)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    return fig
