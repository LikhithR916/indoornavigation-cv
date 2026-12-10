"""Post-SLAM map processing: RANSAC Z-up floor alignment, 2D occupancy grid, and auto graph generation."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from modules.slam.base import MapResult


def _rotation_between_vectors(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix aligning unit vector `src` to unit vector `dst`."""
    a = src / max(float(np.linalg.norm(src)), 1e-12)
    b = dst / max(float(np.linalg.norm(dst)), 1e-12)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    if s < 1e-8:
        if c > 0:
            return np.eye(3, dtype=np.float64)
        # 180-deg rotation around orthogonal axis
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float64)
        return np.eye(3) + 2.0 * (K @ K)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def _fit_plane_ransac(
    points: np.ndarray,
    up_hint: np.ndarray,
    dist_thresh: float = 0.08,
    iterations: int = 250,
    seed: int = 42,
) -> tuple[np.ndarray, float, int]:
    """Fit a plane n.x + d = 0 oriented with n.up_hint > 0 using RANSAC."""
    rng = np.random.default_rng(seed)
    n_pts = len(points)
    if n_pts < 3:
        normal = up_hint / max(float(np.linalg.norm(up_hint)), 1e-9)
        return normal, 0.0, 0

    best_inliers = -1
    best_normal = up_hint / max(float(np.linalg.norm(up_hint)), 1e-9)
    best_d = -float(np.dot(best_normal, np.median(points, axis=0)))

    for _ in range(iterations):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = points[idx[0]], points[idx[1]], points[idx[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm_len = float(np.linalg.norm(normal))
        if norm_len < 1e-6:
            continue
        normal /= norm_len
        if float(np.dot(normal, up_hint)) < 0.5:
            if float(np.dot(-normal, up_hint)) >= 0.5:
                normal = -normal
            else:
                continue
        d = -float(np.dot(normal, p0))
        dists = np.abs(points @ normal + d)
        inliers = int(np.sum(dists <= dist_thresh))
        if inliers > best_inliers:
            best_inliers = inliers
            best_normal = normal
            best_d = d

    # Refine on inliers via SVD
    if best_inliers >= 3:
        dists = np.abs(points @ best_normal + best_d)
        inlier_pts = points[dists <= dist_thresh]
        centroid = np.mean(inlier_pts, axis=0)
        _, _, vh = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
        refined = vh[-1]
        if float(np.dot(refined, up_hint)) < 0:
            refined = -refined
        best_normal = refined / max(float(np.linalg.norm(refined)), 1e-9)
        best_d = -float(np.dot(best_normal, centroid))

    return best_normal, best_d, max(0, best_inliers)


def align_floor_plane_z_up(
    map_result: MapResult,
    camera_height_m: float = 1.45,
) -> MapResult:
    """Estimate the ground plane via RANSAC and align the map so +Z is up and Z=0 is floor."""
    if not map_result.keyframes:
        return map_result

    # Camera -Y axis in world coordinates approximates "up" for handheld walkthroughs
    up_vecs = np.array(
        [-(kf.rotation_cw.T @ np.array([0.0, 1.0, 0.0])) for kf in map_result.keyframes], dtype=np.float64
    )
    mean_up = np.mean(up_vecs, axis=0)
    up_norm = float(np.linalg.norm(mean_up))
    up_hint = (mean_up / up_norm) if up_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    traj_pts = np.array([kf.position_xyz for kf in map_result.keyframes], dtype=np.float64)
    pts_3d = map_result.point_cloud.xyz

    method = "camera_trajectory_ransac"
    inlier_count = 0
    if len(pts_3d) >= 30:
        # Select low-elevation candidate points along up_hint (bottom 25% of point cloud)
        proj = pts_3d @ up_hint
        q_low = float(np.percentile(proj, 25))
        floor_candidates = pts_3d[proj <= q_low + 0.15 * (float(np.max(proj)) - float(np.min(proj)) + 1e-6)]
        if len(floor_candidates) >= 12:
            span = float(np.ptp(proj)) + 1e-6
            normal, _, inlier_count = _fit_plane_ransac(
                floor_candidates,
                up_hint,
                dist_thresh=max(0.03, 0.04 * span),
            )
            method = "point_cloud_floor_ransac"
        else:
            normal, _, inlier_count = _fit_plane_ransac(traj_pts, up_hint, dist_thresh=0.15)
    elif len(traj_pts) >= 3:
        normal, _, inlier_count = _fit_plane_ransac(traj_pts, up_hint, dist_thresh=0.15)
    else:
        normal = up_hint

    R_align = _rotation_between_vectors(normal, np.array([0.0, 0.0, 1.0], dtype=np.float64))

    # Align XY principal direction of trajectory with +X for tidy top-down orientation
    traj_rot = (R_align @ traj_pts.T).T
    if len(traj_rot) >= 2:
        xy = traj_rot[:, :2] - np.mean(traj_rot[:, :2], axis=0)
        cov = np.cov(xy.T) if len(xy) >= 2 else np.eye(2)
        if cov.ndim == 2:
            eigvals, eigvecs = np.linalg.eigh(cov)
            major = eigvecs[:, int(np.argmax(eigvals))]
            if float(np.dot(major, traj_rot[-1, :2] - traj_rot[0, :2])) < 0:
                major = -major
            yaw = math.atan2(major[1], major[0])
            c_y, s_y = math.cos(-yaw), math.sin(-yaw)
            R_xy = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            R_align = R_xy @ R_align

    # Apply rotation
    if len(pts_3d) > 0:
        pts_aligned = (R_align @ pts_3d.T).T
        z_floor = float(np.percentile(pts_aligned[:, 2], 5))
    else:
        pts_aligned = pts_3d
        z_floor = float(np.median((R_align @ traj_pts.T).T[:, 2])) - (
            camera_height_m if map_result.is_scale_calibrated else 0.0
        )

    # Ensure trajectory cameras sit above z_floor (prevent inverted floor if sparse)
    traj_aligned = (R_align @ traj_pts.T).T
    if float(np.median(traj_aligned[:, 2]) - z_floor) < 0.05 and map_result.is_scale_calibrated:
        z_floor = float(np.median(traj_aligned[:, 2])) - camera_height_m

    shift = np.array([0.0, 0.0, -z_floor], dtype=np.float64)
    if len(pts_aligned) > 0:
        map_result.point_cloud.xyz = pts_aligned + shift

    for kf in map_result.keyframes:
        pos_new = (R_align @ kf.position_xyz) + shift
        R_cw_new = kf.rotation_cw @ R_align.T
        t_cw_new = -(R_cw_new @ pos_new)
        forward_world = R_cw_new.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        kf.position_xyz = pos_new
        kf.rotation_cw = R_cw_new
        kf.translation_cw = t_cw_new
        kf.heading_deg = float(math.degrees(math.atan2(forward_world[1], forward_world[0])))

    map_result.floor_plane = {
        "normal_original": normal.tolist(),
        "z_floor_shift": float(z_floor),
        "inliers": int(inlier_count),
        "method": method,
    }
    return map_result


def build_occupancy_grid_2d(
    map_result: MapResult,
    resolution_m: float = 0.25,
    z_min: float = 0.15,
    z_max: float = 2.20,
    corridor_half_width_m: float = 0.65,
    min_points_per_wall_cell: int = 2,
) -> dict[str, Any]:
    """Project 3D point cloud walls/obstacles and walked trajectory corridor into a top-down 2D occupancy grid.

    Grid convention: 0 = free/walkable, 1 = wall/blocked/unknown.
    """
    traj_xy = np.array([kf.position_xyz[:2] for kf in map_result.keyframes], dtype=np.float64)
    pts = map_result.point_cloud.xyz

    if len(traj_xy) == 0 and len(pts) == 0:
        raise ValueError("Cannot build occupancy grid from an empty map.")

    # When uncalibrated, choose adaptive resolution so grid stays bounded (~40..220 cells)
    if not map_result.is_scale_calibrated and len(traj_xy) >= 2:
        extent = max(float(np.ptp(traj_xy[:, 0])), float(np.ptp(traj_xy[:, 1])), 1.0)
        resolution = max(0.05, extent / 96.0)
        z_lo = float(np.percentile(pts[:, 2], 15)) if len(pts) > 10 else 0.05
        z_hi = float(np.percentile(pts[:, 2], 95)) if len(pts) > 10 else 5.0
        corridor_half_w = resolution * 2.5
    else:
        resolution = max(0.05, float(resolution_m))
        z_lo = float(z_min)
        z_hi = float(z_max)
        corridor_half_w = float(corridor_half_width_m)

    all_xy = traj_xy if len(pts) == 0 else (np.vstack([traj_xy, pts[:, :2]]) if len(traj_xy) else pts[:, :2])
    pad = max(1.5, resolution * 6.0)
    min_x, min_y = float(np.min(all_xy[:, 0]) - pad), float(np.min(all_xy[:, 1]) - pad)
    max_x, max_y = float(np.max(all_xy[:, 0]) + pad), float(np.max(all_xy[:, 1]) + pad)

    width_cells = int(np.clip(math.ceil((max_x - min_x) / resolution), 16, 360))
    height_cells = int(np.clip(math.ceil((max_y - min_y) / resolution), 16, 360))
    # Recompute exact resolution if clamped
    res_x = (max_x - min_x) / width_cells
    res_y = (max_y - min_y) / height_cells
    resolution = max(res_x, res_y)

    # Start blocked (1); carve walkable trajectory first, then stamp obstacle walls
    grid = np.ones((height_cells, width_cells), dtype=np.uint8)
    walkable = np.zeros((height_cells, width_cells), dtype=np.uint8)
    wall_counts = np.zeros((height_cells, width_cells), dtype=np.int32)

    def world_to_cell(xy: np.ndarray) -> tuple[int, int]:
        col = int(np.clip((xy[0] - min_x) / resolution, 0, width_cells - 1))
        row = int(np.clip((xy[1] - min_y) / resolution, 0, height_cells - 1))
        return col, row

    thickness = max(1, int(round((2.0 * corridor_half_w) / resolution)))
    if len(traj_xy) == 1:
        c0, r0 = world_to_cell(traj_xy[0])
        cv2.circle(walkable, (c0, r0), max(1, thickness // 2), 1, -1)
    else:
        for a, b in zip(traj_xy, traj_xy[1:]):
            p1 = world_to_cell(a)
            p2 = world_to_cell(b)
            cv2.line(walkable, p1, p2, 1, thickness=thickness)

    grid[walkable == 1] = 0

    if len(pts) > 0:
        wall_mask = (pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)
        wall_pts = pts[wall_mask]
        if len(wall_pts) > 0:
            cols = np.clip(((wall_pts[:, 0] - min_x) / resolution).astype(np.int32), 0, width_cells - 1)
            rows = np.clip(((wall_pts[:, 1] - min_y) / resolution).astype(np.int32), 0, height_cells - 1)
            np.add.at(wall_counts, (rows, cols), 1)
            occupied = wall_counts >= min_points_per_wall_cell
            # Do not overwrite direct camera center line (keep 1-cell clearance on trajectory center)
            center_line = np.zeros_like(walkable)
            for a, b in zip(traj_xy, traj_xy[1:]):
                cv2.line(center_line, world_to_cell(a), world_to_cell(b), 1, thickness=1)
            grid[occupied & (center_line == 0)] = 1

    occ_payload = {
        "grid": grid,
        "origin_xy": (min_x, min_y),
        "resolution_m": float(resolution),
        "width_cells": width_cells,
        "height_cells": height_cells,
        "free_cells": int(np.sum(grid == 0)),
        "blocked_cells": int(np.sum(grid == 1)),
    }
    map_result.occupancy_grid = occ_payload
    return occ_payload


def generate_navigation_graph(
    map_result: MapResult,
    ocr_detections: list[dict[str, Any]] | None = None,
    door_detections: list[dict[str, Any]] | None = None,
    floor: str = "Ground",
    min_node_spacing: float = 2.5,
    turn_angle_deg: float = 35.0,
    loop_merge_dist: float = 1.8,
) -> dict[str, Any]:
    """Automatically generate navigation graph nodes & edges from trajectory, OCR signs, and doors."""
    kfs = map_result.keyframes
    if not kfs:
        return {"locations": [], "connections": [], "keyframe_node_map": {}}

    positions = np.array([kf.position_xyz[:2] for kf in kfs], dtype=np.float64)
    # Adaptive spacing when uncalibrated so short/arbitrary-scale trajectories still yield clear nodes
    total_len = float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1))) if len(positions) > 1 else 0.0
    if not map_result.is_scale_calibrated and total_len > 0:
        eff_spacing = max(0.25, min(min_node_spacing, total_len / 6.0))
        eff_merge = max(0.20, min(loop_merge_dist, eff_spacing * 0.7))
    else:
        eff_spacing = float(min_node_spacing)
        eff_merge = float(loop_merge_dist)

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    kf_to_node: dict[str, str] = {}

    def _add_node(
        name: str,
        category: str,
        xy: np.ndarray,
        z: float,
        desc: str = "",
        kf_idx: int | None = None,
    ) -> str:
        nid = f"auto_node_{len(nodes) + 1:03d}"
        nodes.append(
            {
                "location_id": nid,
                "name": name,
                "floor": floor,
                "category": category,
                "description": desc,
                "x": round(float(xy[0]), 3),
                "y": round(float(xy[1]), 3),
                "z": round(float(z), 3),
                "node_source": "auto",
                "confirmed": False,
                "_kf_idx": kf_idx,
            }
        )
        return nid

    # First node = Entrance / Start
    prev_node_id = _add_node(
        f"Entrance ({floor})",
        "Entrance / Exit",
        positions[0],
        float(kfs[0].position_xyz[2]),
        desc="Auto-generated start of walkthrough",
        kf_idx=0,
    )
    kf_to_node[kfs[0].keyframe_id] = prev_node_id
    last_node_kf_idx = 0
    path_accum = 0.0
    junction_count = 0
    waypoint_count = 0

    for i in range(1, len(kfs)):
        step_dist = float(np.linalg.norm(positions[i] - positions[i - 1]))
        path_accum += step_dist
        is_last = i == len(kfs) - 1

        # Detect sharp turn
        is_turn = False
        if 0 < i < len(kfs) - 1:
            v1 = positions[i] - positions[i - 1]
            v2 = positions[i + 1] - positions[i]
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 1e-4 and n2 > 1e-4:
                cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                angle = math.degrees(math.acos(cos_a))
                if angle >= turn_angle_deg:
                    is_turn = True

        # Detect trajectory revisit / loop junction
        revisited_node_id: str | None = None
        for existing in nodes[:-1]:
            ex_idx = existing.get("_kf_idx")
            if ex_idx is not None and abs(i - int(ex_idx)) >= 6:
                d_ex = float(np.linalg.norm(positions[i] - np.array([existing["x"], existing["y"]])))
                if d_ex <= eff_merge:
                    revisited_node_id = existing["location_id"]
                    break

        if revisited_node_id is not None and revisited_node_id != prev_node_id:
            # Upgrade revisited node to Junction and connect segment
            for existing in nodes:
                if existing["location_id"] == revisited_node_id and existing["category"] == "Corridor":
                    existing["category"] = "Junction"
            prev_node = next(n for n in nodes if n["location_id"] == prev_node_id)
            euclid = float(np.linalg.norm(positions[i] - np.array([prev_node["x"], prev_node["y"]])))
            weight = math.ceil(max(path_accum, euclid, 0.1) * 1000.0) / 1000.0
            edges.append(
                {
                    "source_id": prev_node_id,
                    "target_id": revisited_node_id,
                    "distance": weight,
                    "connection_type": "junction",
                    "bidirectional": True,
                    "accessible": True,
                    "notes": "Auto-detected trajectory loop/branch",
                    "node_source": "auto",
                    "confirmed": False,
                }
            )
            kf_to_node[kfs[i].keyframe_id] = revisited_node_id
            prev_node_id = revisited_node_id
            last_node_kf_idx = i
            path_accum = 0.0
            continue

        if is_turn or is_last or path_accum >= eff_spacing:
            if is_turn:
                junction_count += 1
                cat = "Junction"
                label = f"Junction {junction_count}"
            elif is_last:
                waypoint_count += 1
                cat = "Corridor"
                label = f"End Waypoint {waypoint_count}"
            else:
                waypoint_count += 1
                cat = "Corridor"
                label = f"Corridor {waypoint_count}"

            curr_node_id = _add_node(
                label,
                cat,
                positions[i],
                float(kfs[i].position_xyz[2]),
                desc="Auto-generated from walkthrough trajectory",
                kf_idx=i,
            )
            curr_node = next(n for n in nodes if n["location_id"] == curr_node_id)
            prev_node = next(n for n in nodes if n["location_id"] == prev_node_id)
            euclid = float(math.hypot(curr_node["x"] - prev_node["x"], curr_node["y"] - prev_node["y"]))
            weight = math.ceil(max(path_accum, euclid, 0.1) * 1000.0) / 1000.0
            edges.append(
                {
                    "source_id": prev_node_id,
                    "target_id": curr_node_id,
                    "distance": weight,
                    "connection_type": "corridor",
                    "bidirectional": True,
                    "accessible": True,
                    "notes": "Auto-generated corridor segment",
                    "node_source": "auto",
                    "confirmed": False,
                }
            )
            # Assign intermediate keyframes since last_node_kf_idx to closer of prev / curr
            for mid in range(last_node_kf_idx + 1, i + 1):
                d_prev = float(np.linalg.norm(positions[mid] - np.array([prev_node["x"], prev_node["y"]])))
                d_curr = float(np.linalg.norm(positions[mid] - positions[i]))
                kf_to_node[kfs[mid].keyframe_id] = curr_node_id if d_curr <= d_prev else prev_node_id

            prev_node_id = curr_node_id
            last_node_kf_idx = i
            path_accum = 0.0

    # Assign any trailing keyframes
    for kf in kfs:
        if kf.keyframe_id not in kf_to_node:
            kf_to_node[kf.keyframe_id] = prev_node_id
        kf.node_id = kf_to_node[kf.keyframe_id]

    def _attach_landmark(
        label: str,
        category: str,
        pos_xyz: Any,
        desc: str,
        edge_note: str,
        skip_if_near_categories: set[str] | None = None,
    ) -> str:
        pos = np.asarray(pos_xyz or [0.0, 0.0, 0.0], dtype=np.float64)
        best_node = min(
            nodes,
            key=lambda n: float(np.linalg.norm(pos[:2] - np.array([n["x"], n["y"]]))),
        )
        dist_to_node = float(np.linalg.norm(pos[:2] - np.array([best_node["x"], best_node["y"]])))
        if skip_if_near_categories:
            for n in nodes:
                if n["category"] in skip_if_near_categories:
                    d_ex = float(np.linalg.norm(pos[:2] - np.array([n["x"], n["y"]])))
                    if d_ex <= max(1.0, eff_spacing * 0.55):
                        if desc not in n.get("description", ""):
                            n["description"] = (n.get("description", "") + f" · {desc}").strip(" ·")
                        return str(n["location_id"])
        if dist_to_node <= max(0.8, eff_spacing * 0.45) and best_node["category"] == "Corridor":
            best_node["name"] = label
            best_node["category"] = category
            best_node["description"] = desc
            return str(best_node["location_id"])
        new_id = _add_node(
            label,
            category,
            pos[:2],
            float(pos[2]) if pos.size >= 3 else 0.0,
            desc=desc,
        )
        euclid_d = float(math.hypot(round(float(pos[0]), 3) - best_node["x"], round(float(pos[1]), 3) - best_node["y"]))
        edges.append(
            {
                "source_id": best_node["location_id"],
                "target_id": new_id,
                "distance": math.ceil(max(euclid_d, 0.5) * 1000.0) / 1000.0,
                "connection_type": "door",
                "bidirectional": True,
                "accessible": True,
                "notes": edge_note,
                "node_source": "auto",
                "confirmed": False,
            }
        )
        return new_id

    # Attach OCR room / sign detections
    for det in ocr_detections or []:
        sign_text = str(det.get("normalized_text") or det.get("text") or "").strip()
        if not sign_text:
            continue
        det["nearest_node_id"] = _attach_landmark(
            label=sign_text,
            category="Room",
            pos_xyz=det.get("position_xyz"),
            desc=f"OCR detected sign ({det.get('confidence', 0):.0%})",
            edge_note="Auto-attached OCR room sign",
        )

    # Attach visual doorway / entrance detections
    for door in door_detections or []:
        door_label = str(door.get("label") or "Doorway").strip()
        door_cat = str(door.get("category") or "Entrance / Exit")
        door["nearest_node_id"] = _attach_landmark(
            label=door_label,
            category=door_cat,
            pos_xyz=door.get("position_xyz"),
            desc=f"Visual doorway ({door.get('source', 'geometry')}, {door.get('confidence', 0):.0%})",
            edge_note="Auto-attached visual doorway",
            skip_if_near_categories={"Room", "Entrance / Exit"},
        )

    for n in nodes:
        n.pop("_kf_idx", None)

    return {
        "locations": nodes,
        "connections": edges,
        "keyframe_node_map": kf_to_node,
    }
