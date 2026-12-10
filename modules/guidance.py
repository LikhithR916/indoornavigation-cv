"""Live routing progress tracker, geometric turn-by-turn guidance, and deviation checks."""

from __future__ import annotations

import math
from typing import Any

from modules.indoor_map import IndoorMap
from modules.scale import format_distance

MEN_SHOE_CM: dict[float, float] = {
    5.5: 23.5,
    6.0: 24.1,
    6.5: 24.4,
    7.0: 24.8,
    7.5: 25.4,
    8.0: 25.7,
    8.5: 26.0,
    9.0: 26.7,
    9.5: 27.0,
    10.0: 27.3,
    10.5: 27.9,
    11.0: 28.3,
    11.5: 28.6,
    12.5: 29.4,
    13.5: 30.2,
    14.5: 31.0,
    15.5: 31.8,
}
WOMEN_SHOE_CM: dict[float, float] = {
    2.0: 20.8,
    2.5: 21.3,
    3.0: 21.6,
    3.5: 22.2,
    4.0: 22.5,
    4.5: 23.0,
    5.0: 23.5,
    5.5: 23.8,
    6.0: 24.1,
    6.5: 24.6,
    7.0: 25.1,
    7.5: 25.4,
    8.0: 25.9,
    8.5: 26.2,
    9.0: 26.7,
    9.5: 27.1,
    10.0: 27.6,
}


def estimate_walking_metrics(
    distance: float,
    is_calibrated: bool,
    walking_speed_mps: float = 0.80,
    stride_length_m: float | None = None,
    profile: str = "men",
    uk_shoe_size: float = 8.0,
) -> dict[str, Any]:
    """Estimate walking ETA and approximate step count for calibrated metric distances."""
    if not is_calibrated:
        return {
            "calibrated": False,
            "eta_seconds": None,
            "eta_text": "n/a (uncalibrated)",
            "steps_min": None,
            "steps_max": None,
            "steps_text": "n/a (uncalibrated)",
            "stride_length_m": None,
        }

    dist_m = max(0.0, float(distance))
    speed = max(0.2, float(walking_speed_mps))
    if stride_length_m is not None and stride_length_m > 0.1:
        stride = float(stride_length_m)
    else:
        chart = WOMEN_SHOE_CM if str(profile).strip().lower().startswith("w") else MEN_SHOE_CM
        nearest_sz = min(chart.keys(), key=lambda sz: abs(sz - float(uk_shoe_size)))
        foot_cm = chart[nearest_sz]
        stride = (foot_cm * 2.0 + 5.0) / 100.0

    steps_exact = dist_m / max(stride, 0.2)
    steps_min = math.floor(steps_exact)
    steps_max = math.ceil(steps_exact) + (1 if steps_exact > 0 else 0)
    eta_sec = dist_m / speed
    mins = int(eta_sec // 60)
    secs = int(round(eta_sec % 60))
    if secs == 60:
        mins += 1
        secs = 0
    if mins > 0:
        eta_text = f"{mins} min {secs} sec"
    else:
        eta_text = f"{secs} sec"

    return {
        "calibrated": True,
        "eta_seconds": round(eta_sec, 1),
        "eta_text": eta_text,
        "steps_min": steps_min,
        "steps_max": steps_max,
        "steps_text": f"~{steps_min}-{steps_max} steps" if dist_m > 0 else "0 steps",
        "stride_length_m": round(stride, 3),
    }


def compute_heading_error_deg(
    indoor_map: IndoorMap,
    route: list[str],
    user_pos_xy: tuple[float, float] | None,
    user_heading_deg: float | None,
) -> float | None:
    """Compute signed heading error in [-180, 180) toward the next waypoint on `route`."""
    if not route or len(route) < 2 or user_pos_xy is None or user_heading_deg is None:
        return None
    target_id = route[1]
    loc = indoor_map.locations.get(target_id)
    if not loc or loc.get("x") is None or loc.get("y") is None:
        return None
    dx = float(loc["x"]) - float(user_pos_xy[0])
    dy = float(loc["y"]) - float(user_pos_xy[1])
    if math.hypot(dx, dy) < 1e-4:
        return 0.0
    target_deg = math.degrees(math.atan2(dy, dx))
    err = (target_deg - float(user_heading_deg)) % 360.0
    if err >= 180.0:
        err -= 360.0
    return round(err, 1)


def format_simple_cue(instruction_text: str, status: str = "") -> str:
    """Return a concise UI directional cue: Move straight / Turn left / Turn right / Arrival."""
    low = str(instruction_text or "").lower()
    st_low = str(status or "").lower()
    if st_low == "arrived" or low.startswith("arrive at") or "reached" in low:
        return "You have reached your destination"
    if "left" in low:
        return "Turn left"
    if "right" in low:
        return "Turn right"
    if "take the" in low or "stair" in low or "elevator" in low or "lift" in low:
        return "Change floor ahead"
    if "ahead" in low:
        return "Destination ahead"
    return "Move straight"


def build_turn_instructions(indoor_map: IndoorMap, route: list[str]) -> list[str]:
    """Generate geometric turn-by-turn guidance with calibrated/relative distance labels."""
    if not route:
        return ["No navigable route found."]
    if len(route) == 1:
        loc = indoor_map.locations.get(route[0], {"name": route[0], "floor": "Ground"})
        return [f"You are at {loc['name']} (Floor: {loc.get('floor', 'Ground')})."]

    unit = "m" if indoor_map.is_scale_calibrated else "units"
    instructions: list[str] = []
    start_loc = indoor_map.locations[route[0]]
    instructions.append(f"Start at {start_loc['name']} (Floor: {start_loc.get('floor', 'Ground')}).")

    for idx, (u, v) in enumerate(zip(route, route[1:])):
        loc_u = indoor_map.locations[u]
        loc_v = indoor_map.locations[v]
        detail = indoor_map.edge_details.get((u, v), {})
        dist = float(detail.get("distance", indoor_map.connections[u][v]))
        conn_type = detail.get("connection_type", "corridor")
        turn_hint = indoor_map._turn_hint(route[idx - 1], u, v) if idx > 0 else ""

        floor_u = str(loc_u.get("floor", "Ground"))
        floor_v = str(loc_v.get("floor", "Ground"))
        if floor_u != floor_v:
            step = (
                f"Take the {conn_type} from Floor {floor_u} to Floor {floor_v} ({dist:.1f} {unit}) to {loc_v['name']}."
            )
        elif turn_hint:
            step = f"{turn_hint} at {loc_u['name']}, walk {dist:.1f} {unit} along {conn_type} to {loc_v['name']}."
        else:
            step = f"Walk {dist:.1f} {unit} along {conn_type} to {loc_v['name']}."
        instructions.append(step)

    dest = indoor_map.locations[route[-1]]
    instructions.append(f"Arrive at {dest['name']} (Floor: {dest.get('floor', 'Ground')}).")
    return instructions


def evaluate_live_navigation_progress(
    indoor_map: IndoorMap,
    planned_route: list[str],
    destination_id: str,
    localized_position_xyz: list[float] | tuple[float, float, float] | None,
    nearest_node_id: str | None,
    algorithm: str = "A*",
    accessible_only: bool = False,
    avoid_stairs: bool = False,
    avoid_edges: set[tuple[str, str]] | None = None,
    arrival_threshold: float = 1.5,
    deviation_threshold: float = 3.5,
) -> dict[str, Any]:
    """Track remaining distance, next instruction, arrival, and deviation from live pose."""
    if not planned_route:
        if nearest_node_id and nearest_node_id in indoor_map.locations:
            plan = indoor_map.plan_route(
                nearest_node_id,
                destination_id,
                algorithm=algorithm,
                accessible_only=accessible_only,
                avoid_stairs=avoid_stairs,
                avoid_edges=avoid_edges,
            )
            return {
                "status": "rerouted" if plan["found"] else "disconnected",
                "deviated": True,
                "remaining_distance": plan["total_distance"],
                "remaining_label": format_distance(plan["total_distance"], indoor_map.is_scale_calibrated),
                "next_instruction": plan["directions"][0] if plan["directions"] else "",
                "message": "Planned route from current localized position.",
                "plan": plan,
            }
        return {
            "status": "no_route",
            "deviated": False,
            "remaining_distance": 0.0,
            "remaining_label": format_distance(0.0, indoor_map.is_scale_calibrated),
            "next_instruction": "Select a destination and plan a route.",
            "message": "No active route.",
            "plan": None,
        }

    dest_loc = indoor_map.locations.get(destination_id)
    if (
        localized_position_xyz is not None
        and dest_loc
        and dest_loc.get("x") is not None
        and dest_loc.get("y") is not None
    ):
        dist_to_dest = math.hypot(
            float(localized_position_xyz[0]) - float(dest_loc["x"]),
            float(localized_position_xyz[1]) - float(dest_loc["y"]),
        )
        same_floor = nearest_node_id is None or indoor_map.locations.get(nearest_node_id, {}).get(
            "floor"
        ) == dest_loc.get("floor")
        eff_arrival = arrival_threshold if indoor_map.is_scale_calibrated else min(0.5, arrival_threshold)
        if same_floor and dist_to_dest <= eff_arrival:
            return {
                "status": "arrived",
                "deviated": False,
                "remaining_distance": 0.0,
                "remaining_label": format_distance(0.0, indoor_map.is_scale_calibrated),
                "next_instruction": f"Arrived at {dest_loc['name']}.",
                "message": f"Destination '{dest_loc['name']}' reached.",
                "plan": indoor_map.plan_route(destination_id, destination_id, algorithm=algorithm),
            }

    # Check continuous position distance to nearest edge on planned_route
    off_corridor = False
    if localized_position_xyz is not None and len(planned_route) >= 2:
        px, py = float(localized_position_xyz[0]), float(localized_position_xyz[1])
        min_seg_dist = float("inf")
        for u, v in zip(planned_route, planned_route[1:]):
            lu, lv = indoor_map.locations.get(u, {}), indoor_map.locations.get(v, {})
            if None in (lu.get("x"), lu.get("y"), lv.get("x"), lv.get("y")):
                continue
            ax, ay = float(lu["x"]), float(lu["y"])
            bx, by = float(lv["x"]), float(lv["y"])
            abx, aby = bx - ax, by - ay
            denom = abx * abx + aby * aby
            t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / denom)) if denom > 1e-8 else 0.0
            proj_x, proj_y = ax + t * abx, ay + t * aby
            min_seg_dist = min(min_seg_dist, math.hypot(px - proj_x, py - proj_y))
        eff_dev = deviation_threshold if indoor_map.is_scale_calibrated else max(1.0, deviation_threshold)
        if math.isfinite(min_seg_dist) and min_seg_dist > eff_dev:
            off_corridor = True

    curr_node = nearest_node_id or planned_route[0]
    if curr_node not in indoor_map.locations:
        curr_node = planned_route[0]

    if off_corridor or curr_node not in planned_route:
        dev = indoor_map.check_route_deviation(
            planned_route,
            curr_node,
            destination_id=destination_id,
            algorithm=algorithm,
            accessible_only=accessible_only,
            avoid_stairs=avoid_stairs,
            avoid_edges=avoid_edges,
        )
        plan = dev["plan"]
        rem = float(plan["total_distance"]) if plan else 0.0
        dirs = (
            build_turn_instructions(indoor_map, plan["route"])
            if plan and plan["found"]
            else (plan["directions"] if plan else [])
        )
        if plan and dirs:
            plan["directions"] = dirs
        return {
            "status": dev["status"],
            "deviated": True,
            "remaining_distance": rem,
            "remaining_label": format_distance(rem, indoor_map.is_scale_calibrated),
            "next_instruction": dirs[1] if len(dirs) > 1 else (dirs[0] if dirs else ""),
            "message": dev["message"],
            "plan": plan,
        }

    dev = indoor_map.check_route_deviation(
        planned_route,
        curr_node,
        destination_id=destination_id,
        algorithm=algorithm,
        accessible_only=accessible_only,
        avoid_stairs=avoid_stairs,
        avoid_edges=avoid_edges,
    )
    plan = dev["plan"]
    rem = float(plan["total_distance"]) if plan else 0.0
    dirs = build_turn_instructions(indoor_map, plan["route"]) if plan and plan["found"] else []
    if plan and dirs:
        plan["directions"] = dirs
    return {
        "status": dev["status"],
        "deviated": dev["deviated"],
        "remaining_distance": rem,
        "remaining_label": format_distance(rem, indoor_map.is_scale_calibrated),
        "next_instruction": dirs[1] if len(dirs) > 1 else (dirs[0] if dirs else ""),
        "message": dev["message"],
        "plan": plan,
    }
