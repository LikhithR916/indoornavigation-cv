"""Real-time camera/video navigation loop: throttled localization, progress/rerouting, and HUD."""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Sequence

import cv2
import numpy as np

from modules.camera import build_mobile_video_constraints, get_webrtc_rtc_configuration
from modules.dead_reckoning import StepDeadReckoning, nearest_node_to_xy
from modules.door_detector import DoorDetection, detect_doors_in_frame, draw_door_detections
from modules.guidance import (
    build_turn_instructions,
    compute_heading_error_deg,
    estimate_walking_metrics,
    evaluate_live_navigation_progress,
)
from modules.indoor_map import IndoorMap
from modules.live_localizer import LiveCameraLocalizer
from modules.localization import LocalizationConfig, ORBVisualLocalizer
from modules.ocr import BaseOCRBackend
from modules.pipeline import analyze_local_frame
from modules.qr_anchor import detect_qr_anchor
from modules.scale import format_distance
from modules.slam.base import MapResult


def _infer_turn_angle_deg(state: dict[str, Any]) -> float:
    """Resolve signed steering angle (+left, -right) from heading error or turn instruction."""
    err = state.get("heading_error_deg")
    if err is not None:
        return float(np.clip(float(err), -95.0, 95.0))
    txt = str(state.get("next_instruction") or "").lower()
    if "u-turn" in txt or "turn around" in txt:
        return 90.0
    if "sharp left" in txt or "turn left" in txt:
        return 42.0
    if "slight left" in txt or "keep left" in txt:
        return 22.0
    if "sharp right" in txt or "turn right" in txt:
        return -42.0
    if "slight right" in txt or "keep right" in txt:
        return -22.0
    return 0.0


def _project_ar_waypoints(
    waypoints_xy: list[tuple[float, float, str]],
    user_xy: tuple[float, float],
    heading_deg: float,
    w: int,
    h: int,
    z_near: float = 0.25,
) -> tuple[list[tuple[float, float, float, str]], tuple[float, float, float] | None]:
    """Project 2D world waypoints onto the camera perspective floor plane."""
    rad = math.radians(float(heading_deg))
    cos_h, sin_h = math.cos(rad), math.sin(rad)
    ux, uy = float(user_xy[0]), float(user_xy[1])
    focal = w * 0.85
    horizon_y = h * 0.44
    eye_h = 1.45

    cam_pts: list[tuple[float, float, str]] = []
    for wx, wy, name in waypoints_xy:
        dx = float(wx) - ux
        dy = float(wy) - uy
        fwd = dx * cos_h + dy * sin_h
        right = dx * sin_h - dy * cos_h
        cam_pts.append((right, fwd, name))

    def _to_scr(right: float, fwd: float) -> tuple[float, float]:
        z = max(z_near, fwd)
        sx = w * 0.5 + focal * (right / z)
        sy = min(h * 0.96, horizon_y + (h * 0.70) * (eye_h / z))
        return sx, sy

    projected: list[tuple[float, float, float, str]] = []
    for i in range(len(cam_pts) - 1):
        ra, fa, na = cam_pts[i]
        rb, fb, nb = cam_pts[i + 1]
        if fa < z_near and fb < z_near:
            continue
        if fa < z_near:
            t = (z_near - fa) / max(fb - fa, 1e-6)
            ra, fa = ra + t * (rb - ra), z_near
        elif fb < z_near:
            t = (z_near - fa) / max(fb - fa, 1e-6)
            rb, fb, nb = ra + t * (rb - ra), z_near, ""
        sxa, sya = _to_scr(ra, fa)
        sxb, syb = _to_scr(rb, fb)
        if not projected:
            projected.append((sxa, sya, fa, na))
        projected.append((sxb, syb, fb, nb))

    dest_proj: tuple[float, float, float] | None = None
    if cam_pts:
        rd, fd, _ = cam_pts[-1]
        bearing = math.degrees(math.atan2(rd, fd))  # +right, -left
        if fd >= z_near:
            dsx, _ = _to_scr(rd, fd)
            dest_proj = (dsx, fd, bearing)
        else:
            dest_proj = (-9999.0, fd, bearing)
    return projected, dest_proj


def _draw_floor_ar_arrows(
    canvas: np.ndarray,
    state: dict[str, Any],
    indoor_map: IndoorMap | None = None,
) -> np.ndarray:
    """Overlay perspective multi-segment glowing cyan AR floor path + chevrons."""
    h, w = canvas.shape[:2]
    if h < 120 or w < 160:
        return canvas

    route_status = str(state.get("route_status") or "idle")
    plan = state.get("plan") or {}
    has_active_route = bool(plan.get("found")) or route_status in {"planned", "on_route", "rerouted", "arrived"}
    if not has_active_route:
        return canvas

    overlay = canvas.copy()
    if route_status == "arrived":
        cx, cy = int(w * 0.5), int(h * 0.77)
        rx = max(28, int(w * 0.14))
        ry = max(12, int(rx * 0.42))
        cv2.ellipse(overlay, (cx, cy), (rx + 10, ry + 5), 0, 0, 360, (16, 185, 129), 3, cv2.LINE_AA)
        cv2.ellipse(overlay, (cx, cy), (rx, ry), 0, 0, 360, (0, 216, 255), -1, cv2.LINE_AA)
        blended = cv2.addWeighted(overlay, 0.52, canvas, 0.48, 0.0)
        cv2.ellipse(blended, (cx, cy), (rx, ry), 0, 0, 360, (224, 247, 255), 2, cv2.LINE_AA)
        cv2.putText(
            blended,
            "ARRIVED",
            (cx - 42, cy + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return blended

    route = plan.get("route") or []
    user_xy = state.get("user_pos_xy")
    if indoor_map is not None and user_xy is not None and len(route) >= 2:
        pts_xy: list[tuple[float, float, str]] = []
        for lid in route:
            loc = indoor_map.locations.get(lid, {})
            if loc.get("x") is not None and loc.get("y") is not None:
                pts_xy.append((float(loc["x"]), float(loc["y"]), str(loc.get("name") or lid)))
        if len(pts_xy) >= 2:
            hdg = float(state.get("heading_deg") or 0.0)
            proj, _ = _project_ar_waypoints(pts_xy, (float(user_xy[0]), float(user_xy[1])), hdg, w, h)
            if len(proj) >= 2:
                poly_pts = np.array([[int(round(p[0])), int(round(p[1]))] for p in proj], dtype=np.int32)
                cv2.polylines(overlay, [poly_pts], False, (0, 150, 235), max(10, int(w * 0.028)), cv2.LINE_AA)
                for p in proj[:-1]:
                    if p[3]:
                        cv2.circle(overlay, (int(round(p[0])), int(round(p[1]))), 6, (255, 255, 255), -1, cv2.LINE_AA)
                for idx in range(len(proj) - 1):
                    x1, y1, d1, _ = proj[idx]
                    x2, y2, d2, _ = proj[idx + 1]
                    seg_len = math.hypot(x2 - x1, y2 - y1)
                    if seg_len < 16:
                        continue
                    ang = math.atan2(y2 - y1, x2 - x1)
                    fwd = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
                    right = np.array([-fwd[1], fwd[0]], dtype=np.float64)
                    for t in (0.32, 0.70):
                        pt_x = x1 + t * (x2 - x1)
                        pt_y = y1 + t * (y2 - y1)
                        depth_scale = max(0.45, min(1.0, 2.2 / max(0.8, 0.5 * (d1 + d2))))
                        half_w = max(11.0, w * 0.062 * depth_scale)
                        len_f = max(10.0, h * 0.055 * depth_scale)
                        thick = max(5.0, len_f * 0.48)
                        c_pt = np.array([pt_x, pt_y], dtype=np.float64)
                        poly = np.array(
                            [
                                c_pt + fwd * len_f,
                                c_pt + right * half_w,
                                c_pt - fwd * (thick * 0.35) + right * (half_w * 0.72),
                                c_pt + fwd * (len_f - thick),
                                c_pt - fwd * (thick * 0.35) - right * (half_w * 0.72),
                                c_pt - right * half_w,
                            ],
                            dtype=np.int32,
                        )
                        cv2.fillPoly(overlay, [poly], (0, 200, 255))
                        cv2.polylines(overlay, [poly], True, (224, 248, 255), 1, cv2.LINE_AA)
                blended = cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0.0)
                cv2.polylines(blended, [poly_pts], False, (0, 216, 255), 2, cv2.LINE_AA)
                return blended

    steer_deg = _infer_turn_angle_deg(state)
    # Positive steer_deg (+left) shifts far endpoint left (-X in screen pixels)
    lateral_shift = -math.sin(math.radians(np.clip(steer_deg, -75.0, 75.0))) * (w * 0.30)

    # Quadratic Bezier curve along perspective floor plane (t=0 near bottom, t=1 far horizon)
    p0 = np.array([w * 0.50, h * 0.93], dtype=np.float64)
    p1 = np.array([w * 0.50 + lateral_shift * 0.28, h * 0.75], dtype=np.float64)
    p2 = np.array([w * 0.50 + lateral_shift, h * 0.57], dtype=np.float64)

    def _curve_pt(t: float) -> tuple[np.ndarray, float]:
        mt = 1.0 - t
        pt = (mt * mt) * p0 + (2.0 * mt * t) * p1 + (t * t) * p2
        deriv = 2.0 * mt * (p1 - p0) + 2.0 * t * (p2 - p1)
        # Forward vector in screen coords -> angle in radians where -Y is forward up-screen
        ang = math.atan2(deriv[1], deriv[0])
        return pt, ang

    # Subtle glowing floor ribbon guide underneath chevrons
    ribbon_pts = np.array([_curve_pt(t)[0] for t in np.linspace(0.0, 1.0, 14)], dtype=np.int32)
    cv2.polylines(overlay, [ribbon_pts], False, (0, 150, 235), max(8, int(w * 0.025)), cv2.LINE_AA)

    # 3 perspective-scaled glowing cyan-blue chevrons along the floor curve
    for t in (0.14, 0.44, 0.74):
        center, ang = _curve_pt(t)
        depth_scale = 1.0 - 0.42 * t
        fwd = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
        right = np.array([-fwd[1], fwd[0]], dtype=np.float64)

        half_w = max(14.0, w * 0.075 * depth_scale)
        len_f = max(12.0, h * 0.065 * depth_scale)
        thick = max(6.0, len_f * 0.48)

        # Apply perspective squash vertically for flat floor appearance
        squash = 0.62
        tip = center + fwd * len_f
        wing_l = center - right * half_w + np.array([0.0, 4.0 * squash])
        wing_r = center + right * half_w + np.array([0.0, 4.0 * squash])
        inner = center + fwd * (len_f - thick)
        in_l = center - fwd * (thick * 0.35) - right * (half_w * 0.72)
        in_r = center - fwd * (thick * 0.35) + right * (half_w * 0.72)

        poly = np.array([tip, wing_r, in_r, inner, in_l, wing_l], dtype=np.int32)
        cv2.fillPoly(overlay, [poly], (0, 200, 255))
        cv2.polylines(overlay, [poly], True, (210, 250, 255), 2, cv2.LINE_AA)

    blended = cv2.addWeighted(overlay, 0.64, canvas, 0.36, 0.0)
    # Crisp foreground rim highlight
    for t in (0.14, 0.44, 0.74):
        center, ang = _curve_pt(t)
        depth_scale = 1.0 - 0.42 * t
        fwd = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
        right = np.array([-fwd[1], fwd[0]], dtype=np.float64)
        half_w = max(14.0, w * 0.075 * depth_scale)
        len_f = max(12.0, h * 0.065 * depth_scale)
        thick = max(6.0, len_f * 0.48)
        squash = 0.62
        poly = np.array(
            [
                center + fwd * len_f,
                center + right * half_w + np.array([0.0, 4.0 * squash]),
                center - fwd * (thick * 0.35) + right * (half_w * 0.72),
                center + fwd * (len_f - thick),
                center - fwd * (thick * 0.35) - right * (half_w * 0.72),
                center - right * half_w + np.array([0.0, 4.0 * squash]),
            ],
            dtype=np.int32,
        )
        cv2.polylines(blended, [poly], True, (190, 248, 255), 1, cv2.LINE_AA)
    return blended


def _draw_destination_pin(
    canvas: np.ndarray,
    state: dict[str, Any],
    indoor_map: IndoorMap | None,
) -> np.ndarray:
    """Overlay an AR red 3D destination pin + room pill steered by heading error."""
    h, w = canvas.shape[:2]
    if h < 140 or w < 180:
        return canvas

    plan = state.get("plan") or {}
    route = plan.get("route") or []
    route_status = str(state.get("route_status") or "idle")
    has_active_route = bool(plan.get("found")) or route_status in {"planned", "on_route", "rerouted", "arrived"}
    if not has_active_route:
        return canvas

    dest_name = str(state.get("destination_name") or "")
    if not dest_name and indoor_map is not None and route:
        dest_obj = indoor_map.locations.get(route[-1], {})
        dest_name = str(dest_obj.get("name") or route[-1])
    if not dest_name:
        return canvas

    steer_deg = _infer_turn_angle_deg(state)
    shift_x = -math.sin(math.radians(np.clip(steer_deg, -75.0, 75.0))) * (w * 0.28)
    user_xy = state.get("user_pos_xy")
    if indoor_map is not None and user_xy is not None and route:
        dloc = indoor_map.locations.get(route[-1], {})
        if dloc.get("x") is not None and dloc.get("y") is not None:
            pts = [(float(dloc["x"]), float(dloc["y"]), dest_name)]
            _, dproj = _project_ar_waypoints(
                [(float(user_xy[0]), float(user_xy[1]), "Me"), pts[0]],
                (float(user_xy[0]), float(user_xy[1])),
                float(state.get("heading_deg") or 0.0),
                w,
                h,
            )
            if dproj is not None:
                dsx, _, _ = dproj
                if dsx > -w:
                    shift_x = dsx - w * 0.5
    rem = state.get("remaining_distance")
    near_factor = 1.25 if route_status == "arrived" or (rem is not None and float(rem) < 4.0) else 1.0
    cx = int(np.clip(w * 0.50 + shift_x, w * 0.18, w * 0.82))
    tip_y = int(h * 0.50)
    r = max(12, int(round(min(w, h) * 0.042 * near_factor)))
    head_y = tip_y - int(round(r * 2.1))

    overlay = canvas.copy()
    tri = np.array(
        [
            [cx, tip_y],
            [cx - int(round(r * 0.92)), head_y + int(round(r * 0.35))],
            [cx + int(round(r * 0.92)), head_y + int(round(r * 0.35))],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(overlay, [tri], (220, 38, 38))
    cv2.circle(overlay, (cx, head_y), r, (220, 38, 38), -1, cv2.LINE_AA)
    blended = cv2.addWeighted(overlay, 0.86, canvas, 0.14, 0.0)
    cv2.circle(blended, (cx, head_y), r, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(blended, (cx, head_y), max(4, int(round(r * 0.38))), (255, 255, 255), -1, cv2.LINE_AA)

    label = dest_name[:22]
    font_scale = 0.48
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    bx0 = max(6, cx - tw // 2 - 8)
    bx1 = min(w - 6, cx + tw // 2 + 8)
    by0 = max(6, head_y - r - th - 12)
    by1 = max(by0 + th + 8, head_y - r - 4)
    cv2.rectangle(blended, (bx0, by0), (bx1, by1), (15, 41, 74), -1)
    cv2.rectangle(blended, (bx0, by0), (bx1, by1), (96, 165, 250), 1)
    cv2.putText(
        blended,
        label,
        (bx0 + 8, by1 - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return blended


def _draw_corner_minimap(
    canvas: np.ndarray,
    indoor_map: IndoorMap | None,
    state: dict[str, Any],
) -> np.ndarray:
    """Draw a compact top-down corner route minimap onto the bottom-right HUD."""
    if indoor_map is None or not indoor_map.locations:
        return canvas
    h, w = canvas.shape[:2]
    size = max(78, min(132, int(min(w, h) * 0.25)))
    pad = 10
    if w < size + 40 or h < size + 90:
        return canvas

    x0 = w - size - pad
    y0 = h - size - pad
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + size, y0 + size), (11, 18, 32), -1)
    canvas = cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0.0)
    cv2.rectangle(canvas, (x0, y0), (x0 + size, y0 + size), (56, 189, 248), 1)

    pts = [
        (float(loc["x"]), float(loc["y"]))
        for loc in indoor_map.locations.values()
        if loc.get("x") is not None and loc.get("y") is not None
    ]
    if not pts:
        return canvas
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y, 2.0)
    cx0, cy0 = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
    scale = (size * 0.74) / span
    mx0 = x0 + size * 0.5
    my0 = y0 + size * 0.5

    def _to_mini(wx: float, wy: float) -> tuple[int, int]:
        px = int(round(mx0 + (wx - cx0) * scale))
        py = int(round(my0 - (wy - cy0) * scale))
        return (int(np.clip(px, x0 + 4, x0 + size - 4)), int(np.clip(py, y0 + 4, y0 + size - 4)))

    for u, v in indoor_map.edge_details.keys():
        lu, lv = indoor_map.locations.get(u), indoor_map.locations.get(v)
        if lu and lv and lu.get("x") is not None and lv.get("x") is not None:
            cv2.line(
                canvas,
                _to_mini(float(lu["x"]), float(lu["y"])),
                _to_mini(float(lv["x"]), float(lv["y"])),
                (71, 85, 105),
                1,
                cv2.LINE_AA,
            )

    plan = state.get("plan") or {}
    route = plan.get("route") or []
    for a, b in zip(route, route[1:]):
        la, lb = indoor_map.locations.get(a), indoor_map.locations.get(b)
        if la and lb and la.get("x") is not None and lb.get("x") is not None:
            cv2.line(
                canvas,
                _to_mini(float(la["x"]), float(la["y"])),
                _to_mini(float(lb["x"]), float(lb["y"])),
                (0, 216, 255),
                2,
                cv2.LINE_AA,
            )

    if route:
        dest = indoor_map.locations.get(route[-1])
        if dest and dest.get("x") is not None and dest.get("y") is not None:
            cv2.circle(canvas, _to_mini(float(dest["x"]), float(dest["y"])), 4, (244, 63, 94), -1, cv2.LINE_AA)

    upos = state.get("user_pos_xy")
    if upos is not None:
        ux, uy = _to_mini(float(upos[0]), float(upos[1]))
        hdg = math.radians(float(state.get("heading_deg") or 0.0))
        tip = (int(round(ux + 8 * math.cos(hdg))), int(round(uy - 8 * math.sin(hdg))))
        cv2.circle(canvas, (ux, uy), 4, (74, 222, 128), -1, cv2.LINE_AA)
        cv2.line(canvas, (ux, uy), tip, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def draw_realtime_nav_hud(
    image_rgb: np.ndarray,
    state: dict[str, Any],
    doors: list[DoorDetection] | None = None,
    indoor_map: IndoorMap | None = None,
) -> np.ndarray:
    """Overlay AR floor direction arrows, 3D destination pin, corner minimap, live status, and safety pill."""
    canvas = draw_door_detections(image_rgb, doors or []) if doors else image_rgb.copy()
    canvas = _draw_floor_ar_arrows(canvas, state, indoor_map=indoor_map)
    canvas = _draw_destination_pin(canvas, state, indoor_map)
    canvas = _draw_corner_minimap(canvas, indoor_map, state)
    h, w = canvas.shape[:2]
    bar_h = max(78, min(96, int(0.22 * h)))

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (11, 18, 32), -1)
    canvas = cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0.0)

    localized = bool(state.get("localized"))
    loc_name = str(state.get("location_name") or "Searching...")
    conf = float(state.get("confidence") or 0.0)
    status_color = (52, 211, 153) if localized else (251, 191, 36)
    loc_line = f"LOC: {loc_name} ({conf:.0%})" if localized else f"LOC: {state.get('status') or 'Searching...'}"
    cv2.putText(canvas, loc_line[:52], (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, status_color, 2, cv2.LINE_AA)

    nav_txt = str(state.get("next_instruction") or state.get("route_status") or "Select a route to start")
    cv2.putText(canvas, nav_txt[:60], (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (229, 237, 247), 1, cv2.LINE_AA)

    dist_lbl = str(state.get("remaining_label") or "")
    eta_lbl = str(state.get("eta_text") or "")
    dest_title = str(state.get("destination_name") or "")
    if dist_lbl:
        meta = f"{dist_lbl} | ETA: {eta_lbl}" if eta_lbl and eta_lbl != "n/a (uncalibrated)" else dist_lbl
        cv2.putText(canvas, meta[:48], (12, bar_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (56, 189, 248), 1, cv2.LINE_AA)
    elif dest_title:
        cv2.putText(
            canvas,
            f"DEST: {dest_title}"[:48],
            (12, bar_h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (56, 189, 248),
            1,
            cv2.LINE_AA,
        )

    if state.get("qr_payload") or (localized and conf >= 0.65):
        badge_txt = "SCAN SUCCESSFUL" if state.get("qr_payload") else "POSITION LOCKED"
        cv2.rectangle(canvas, (12, bar_h + 6), (176, bar_h + 28), (16, 185, 129), -1)
        cv2.putText(
            canvas, badge_txt, (20, bar_h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA
        )

    safety = state.get("safety") or {}
    sev = safety.get("severity", "clear")
    if sev == "danger":
        pill_col = (248, 113, 113)
        pill_txt = "OBSTACLE AHEAD"
    elif sev == "warning":
        pill_col = (251, 191, 36)
        pill_txt = "CAUTION"
    else:
        pill_col = (52, 211, 153)
        pill_txt = "CLEAR"
    cv2.putText(
        canvas,
        pill_txt,
        (max(12, w - 165), 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        pill_col,
        2,
        cv2.LINE_AA,
    )
    return canvas


class RealtimeNavigationController:
    """Thread-safe controller driving live webcam (WebRTC) and auto-walk video navigation."""

    def __init__(
        self,
        indoor_map: IndoorMap,
        destination_id: str,
        slam_map: MapResult | None = None,
        reference_records: list[dict[str, Any]] | None = None,
        ocr_records: list[dict[str, Any]] | None = None,
        ocr_patterns: Sequence[str] | None = None,
        ocr_backend: BaseOCRBackend | None = None,
        floor: str | None = None,
        algorithm: str = "A*",
        accessible_only: bool = False,
        avoid_stairs: bool = False,
        avoid_edges: set[tuple[str, str]] | None = None,
        walking_speed_mps: float = 0.80,
        profile: str = "men",
        uk_shoe_size: float = 8.0,
        loc_config: LocalizationConfig | None = None,
        min_loc_interval_s: float = 0.30,
    ) -> None:
        self._lock = threading.Lock()
        self.indoor_map = indoor_map
        self.destination_id = destination_id
        self.slam_map = slam_map
        self.reference_records = list(reference_records or [])
        self.ocr_records = list(ocr_records or [])
        self.ocr_patterns = list(ocr_patterns) if ocr_patterns is not None else None
        self.floor = floor
        self.algorithm = algorithm
        self.accessible_only = accessible_only
        self.avoid_stairs = avoid_stairs
        self.avoid_edges = set(avoid_edges or ())
        self.walking_speed_mps = walking_speed_mps
        self.profile = profile
        self.uk_shoe_size = uk_shoe_size
        self.min_loc_interval_s = float(min_loc_interval_s)

        self.live_localizer = LiveCameraLocalizer(ocr_backend=ocr_backend)
        self.orb_localizer = ORBVisualLocalizer(loc_config or LocalizationConfig())
        self.dead_reckoning = StepDeadReckoning()
        self._last_process_ts = 0.0
        self._frame_counter = 0
        self._active_plan: dict[str, Any] | None = None
        self._last_doors: list[DoorDetection] = []
        dest_obj = self.indoor_map.locations.get(destination_id, {})
        self._state: dict[str, Any] = {
            "frames_processed": 0,
            "localized": False,
            "status": "Waiting for frames",
            "reason": "",
            "location_id": None,
            "location_name": None,
            "destination_id": destination_id,
            "destination_name": str(dest_obj.get("name") or destination_id),
            "confidence": 0.0,
            "inliers": 0,
            "good_matches": 0,
            "position_xyz": None,
            "user_pos_xy": None,
            "heading_deg": None,
            "latency_ms": 0.0,
            "fps": 0.0,
            "plan": None,
            "deviation": None,
            "remaining_distance": None,
            "remaining_label": "",
            "eta_text": "",
            "steps_text": "",
            "next_instruction": "",
            "heading_error_deg": None,
            "route_status": "idle",
            "audio_event": "idle",
            "doors_detected": 0,
            "safety": {"severity": "clear", "alert": "Awaiting camera frame."},
            "local_analysis": None,
            "candidates": [],
            "ocr_texts": [],
            "qr_payload": None,
        }

    def update_routing_target(
        self,
        destination_id: str,
        algorithm: str = "A*",
        accessible_only: bool = False,
        avoid_stairs: bool = False,
        avoid_edges: set[tuple[str, str]] | None = None,
        walking_speed_mps: float = 0.80,
        profile: str = "men",
        uk_shoe_size: float = 8.0,
    ) -> None:
        with self._lock:
            changed = destination_id != self.destination_id or algorithm != self.algorithm
            self.destination_id = destination_id
            self.algorithm = algorithm
            self.accessible_only = accessible_only
            self.avoid_stairs = avoid_stairs
            self.avoid_edges = set(avoid_edges or ())
            self.walking_speed_mps = walking_speed_mps
            self.profile = profile
            self.uk_shoe_size = uk_shoe_size
            dest_obj = self.indoor_map.locations.get(destination_id, {})
            self._state["destination_id"] = destination_id
            self._state["destination_name"] = str(dest_obj.get("name") or destination_id)
            if changed:
                self._active_plan = None

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def clear_navigation(self) -> dict[str, Any]:
        """Reset active route plan and anchor state while keeping camera live."""
        with self._lock:
            self._active_plan = None
            self.dead_reckoning.reset()
            self._state.update(
                {
                    "plan": None,
                    "deviation": None,
                    "remaining_distance": None,
                    "remaining_label": "",
                    "eta_text": "",
                    "steps_text": "",
                    "next_instruction": "",
                    "heading_error_deg": None,
                    "route_status": "idle",
                    "audio_event": "idle",
                }
            )
            return dict(self._state)

    def set_anchor_plan(self, source_id: str, heading_deg: float | None = None) -> dict[str, Any]:
        """Anchor starting location manually/via QR so AR arrows + destination pin show immediately."""
        with self._lock:
            loc = self.indoor_map.locations.get(source_id)
            if loc is None:
                return dict(self._state)
            user_xy = (
                (float(loc["x"]), float(loc["y"])) if loc.get("x") is not None and loc.get("y") is not None else None
            )
            plan = self.indoor_map.plan_route(
                source_id,
                self.destination_id,
                algorithm=self.algorithm,
                accessible_only=self.accessible_only,
                avoid_stairs=self.avoid_stairs,
                avoid_edges=self.avoid_edges,
            )
            if plan["found"]:
                plan["directions"] = build_turn_instructions(self.indoor_map, plan["route"])
            if heading_deg is None:
                heading_val = 0.0
                route_ids = plan.get("route") or []
                if len(route_ids) >= 2 and user_xy is not None:
                    nxt = self.indoor_map.locations.get(route_ids[1], {})
                    if nxt.get("x") is not None and nxt.get("y") is not None:
                        heading_val = float(
                            math.degrees(math.atan2(float(nxt["y"]) - user_xy[1], float(nxt["x"]) - user_xy[0]))
                        )
            else:
                heading_val = float(heading_deg)
            if user_xy is not None:
                self.dead_reckoning.set_visual_anchor(user_xy, heading_val)
            self._active_plan = plan
            rem_dist = float(plan["total_distance"]) if plan.get("found") else None
            rem_label = format_distance(rem_dist, self.indoor_map.is_scale_calibrated) if rem_dist is not None else ""
            dirs = plan.get("directions") or []
            next_instr = dirs[1] if len(dirs) > 1 else (dirs[0] if dirs else "")
            head_err = (
                compute_heading_error_deg(self.indoor_map, plan["route"], user_xy, heading_val)
                if plan.get("found")
                else None
            )
            dest_obj = self.indoor_map.locations.get(self.destination_id, {})
            self._state.update(
                {
                    "localized": True,
                    "status": f"Anchored at {loc['name']}",
                    "location_id": source_id,
                    "location_name": loc["name"],
                    "destination_id": self.destination_id,
                    "destination_name": str(dest_obj.get("name") or self.destination_id),
                    "confidence": 1.0,
                    "user_pos_xy": user_xy,
                    "heading_deg": heading_val,
                    "plan": plan,
                    "deviation": None,
                    "remaining_distance": rem_dist,
                    "remaining_label": rem_label,
                    "next_instruction": next_instr,
                    "heading_error_deg": head_err,
                    "route_status": "planned" if plan.get("found") else "blocked",
                    "audio_event": "localized" if plan.get("found") else "idle",
                }
            )
            return dict(self._state)

    def _localize_unlocked(self, frame_rgb: np.ndarray) -> dict[str, Any]:
        if self.slam_map is not None and len(self.slam_map.point_cloud.xyz) > 0:
            pose_res = self.live_localizer.localize_frame(
                frame_rgb,
                self.slam_map,
                indoor_map=self.indoor_map,
                ocr_records=self.ocr_records,
                ocr_patterns=self.ocr_patterns,
                floor=self.floor,
                apply_smoothing=True,
            )
            nid = pose_res.get("nearest_node_id")
            return {
                "localized": bool(pose_res["localized"]),
                "status": "Localized (6-DoF PnP)" if pose_res["localized"] else "Unknown location (rejected)",
                "reason": pose_res.get("reason", ""),
                "location_id": nid,
                "location_name": self.indoor_map.locations[nid]["name"] if nid in self.indoor_map.locations else None,
                "confidence": float(pose_res.get("confidence", 0.0)),
                "good_matches": int(pose_res.get("good_matches", 0)),
                "inliers": int(pose_res.get("inliers", 0)),
                "position_xyz": pose_res.get("position_xyz"),
                "heading_deg": pose_res.get("heading_deg"),
                "latency_ms": pose_res.get("latency_ms", 0.0),
                "ocr_texts": pose_res.get("ocr_texts", []),
                "qr_payload": pose_res.get("qr_payload"),
                "candidates": pose_res.get("candidates", []),
            }

        qr_det = detect_qr_anchor(frame_rgb)
        if qr_det is not None:
            norm_qr = qr_det.payload.strip().upper()
            start_tok = norm_qr.split("->", 1)[0].strip() if "->" in norm_qr else norm_qr
            for lid, lobj in self.indoor_map.locations.items():
                lqr = str(lobj.get("qr_code", "")).strip().upper()
                lname = str(lobj.get("name", "")).strip().upper()
                if (lqr and lqr in {norm_qr, start_tok}) or lname in {norm_qr, start_tok}:
                    return {
                        "localized": True,
                        "status": f"Localized via QR Anchor ({qr_det.stage})",
                        "reason": f"Decoded QR '{qr_det.payload}' matched '{lobj['name']}'.",
                        "location_id": lid,
                        "location_name": lobj["name"],
                        "confidence": 0.92,
                        "good_matches": 0,
                        "inliers": 0,
                        "position_xyz": None,
                        "heading_deg": -(qr_det.bearing_deg or 0.0),
                        "qr_payload": qr_det.payload,
                        "candidates": [],
                        "ocr_texts": [],
                    }

        res = self.orb_localizer.localize(frame_rgb, self.reference_records)
        res.setdefault("ocr_texts", [])
        res.setdefault("qr_payload", None)
        res.setdefault("position_xyz", None)
        res.setdefault("heading_deg", None)
        return res

    def process_frame(
        self,
        frame_rgb: np.ndarray,
        force: bool = False,
        run_obstacles: bool = True,
        run_doors: bool = True,
        use_detection: bool = False,
        confidence: float = 0.35,
    ) -> dict[str, Any]:
        """Process one live frame cleanly; throttles repeated heavy calls inside live streams."""
        now = time.perf_counter()
        with self._lock:
            if not force and (now - self._last_process_ts) < self.min_loc_interval_s:
                return dict(self._state)

        t0 = time.perf_counter()
        loc_res = self._localize_unlocked(frame_rgb)
        doors = detect_doors_in_frame(frame_rgb) if run_doors else []
        local_obs = (
            analyze_local_frame(
                frame_rgb,
                use_detection=use_detection,
                confidence=confidence,
                use_segmentation=False,
                use_depth=False,
            )
            if run_obstacles
            else None
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        fps = 1000.0 / max(elapsed_ms, 1.0)

        with self._lock:
            self._last_process_ts = time.perf_counter()
            self._frame_counter += 1
            self._last_doors = doors

            prev_loc = self._state.get("location_id")
            user_xy = self._state.get("user_pos_xy")
            user_heading = self._state.get("heading_deg")
            dev_report: dict[str, Any] | None = self._state.get("deviation")
            audio_event = "idle"

            if loc_res["localized"] and loc_res["location_id"]:
                curr_id = str(loc_res["location_id"])
                if loc_res.get("position_xyz") is not None:
                    pxyz = loc_res["position_xyz"]
                    user_xy = (float(pxyz[0]), float(pxyz[1]))
                else:
                    lobj = self.indoor_map.locations.get(curr_id, {})
                    if lobj.get("x") is not None and lobj.get("y") is not None:
                        user_xy = (float(lobj["x"]), float(lobj["y"]))
                if loc_res.get("heading_deg") is not None:
                    user_heading = float(loc_res["heading_deg"])
                if user_xy is not None:
                    self.dead_reckoning.set_visual_anchor(user_xy, user_heading)

                active_plan = self._active_plan
                if (
                    active_plan
                    and active_plan.get("found")
                    and active_plan.get("route", [None])[-1] == self.destination_id
                ):
                    dev_report = evaluate_live_navigation_progress(
                        self.indoor_map,
                        active_plan["route"],
                        self.destination_id,
                        loc_res.get("position_xyz"),
                        curr_id,
                        algorithm=self.algorithm,
                        accessible_only=self.accessible_only,
                        avoid_stairs=self.avoid_stairs,
                        avoid_edges=self.avoid_edges,
                    )
                    if dev_report.get("plan"):
                        self._active_plan = dev_report["plan"]
                    if dev_report["status"] == "arrived":
                        audio_event = "arrived"
                    elif dev_report["deviated"]:
                        audio_event = "rerouted"
                    elif curr_id != prev_loc:
                        audio_event = "turn"
                else:
                    new_plan = self.indoor_map.plan_route(
                        curr_id,
                        self.destination_id,
                        algorithm=self.algorithm,
                        accessible_only=self.accessible_only,
                        avoid_stairs=self.avoid_stairs,
                        avoid_edges=self.avoid_edges,
                    )
                    if new_plan["found"]:
                        new_plan["directions"] = build_turn_instructions(self.indoor_map, new_plan["route"])
                    self._active_plan = new_plan
                    dev_report = None
                    if new_plan["found"]:
                        audio_event = "localized"
            elif local_obs and local_obs["safety"]["severity"] == "danger":
                audio_event = "warning"

            active_plan = self._active_plan
            rem_dist: float | None = None
            rem_label = ""
            eta_text = ""
            steps_text = ""
            next_instr = ""
            head_err: float | None = None
            route_status = "idle"

            if dev_report:
                rem_dist = dev_report.get("remaining_distance")
                rem_label = str(dev_report.get("remaining_label") or "")
                next_instr = str(dev_report.get("next_instruction") or dev_report.get("message") or "")
                route_status = str(dev_report.get("status") or "on_route")
            elif active_plan and active_plan.get("found"):
                rem_dist = float(active_plan["total_distance"])
                rem_label = format_distance(rem_dist, self.indoor_map.is_scale_calibrated)
                dirs = active_plan.get("directions") or []
                next_instr = dirs[1] if len(dirs) > 1 else (dirs[0] if dirs else "")
                route_status = "planned"

            if rem_dist is not None:
                wm = estimate_walking_metrics(
                    rem_dist,
                    is_calibrated=self.indoor_map.is_scale_calibrated,
                    walking_speed_mps=self.walking_speed_mps,
                    profile=self.profile,
                    uk_shoe_size=self.uk_shoe_size,
                )
                eta_text = str(wm["eta_text"])
                steps_text = str(wm["steps_text"])

            if active_plan and active_plan.get("found"):
                head_err = compute_heading_error_deg(
                    self.indoor_map,
                    active_plan["route"],
                    user_xy,
                    user_heading,
                )

            self._state = {
                "frames_processed": self._frame_counter,
                "localized": bool(loc_res["localized"]),
                "status": str(loc_res["status"]),
                "reason": str(loc_res.get("reason") or ""),
                "location_id": loc_res.get("location_id") or (prev_loc if self._active_plan else None),
                "location_name": loc_res.get("location_name")
                or (self._state.get("location_name") if self._active_plan else None),
                "destination_id": self.destination_id,
                "destination_name": str(
                    self.indoor_map.locations.get(self.destination_id, {}).get("name") or self.destination_id
                ),
                "confidence": float(loc_res.get("confidence", 0.0)),
                "inliers": int(loc_res.get("inliers", 0)),
                "good_matches": int(loc_res.get("good_matches", 0)),
                "position_xyz": loc_res.get("position_xyz"),
                "user_pos_xy": user_xy,
                "heading_deg": user_heading,
                "latency_ms": round(elapsed_ms, 1),
                "fps": round(fps, 1),
                "plan": self._active_plan,
                "deviation": dev_report,
                "remaining_distance": rem_dist,
                "remaining_label": rem_label,
                "eta_text": eta_text,
                "steps_text": steps_text,
                "next_instruction": next_instr,
                "heading_error_deg": head_err,
                "route_status": route_status,
                "audio_event": audio_event,
                "doors_detected": len(doors),
                "safety": local_obs["safety"] if local_obs else self._state["safety"],
                "local_analysis": local_obs,
                "candidates": loc_res.get("candidates", []),
                "ocr_texts": loc_res.get("ocr_texts", []),
                "qr_payload": loc_res.get("qr_payload"),
            }
            return dict(self._state)

    def step_forward(
        self,
        steps: int = 1,
        heading_deg: float | None = None,
        stride_length_m: float | None = None,
    ) -> dict[str, Any]:
        """Advance pose via IMU/pedometer dead-reckoning between visual fixes."""
        with self._lock:
            if stride_length_m is not None:
                self.dead_reckoning.set_stride_length(stride_length_m)
            snap_dr = self.dead_reckoning.advance_steps(steps=steps, heading_deg=heading_deg)
            if snap_dr.pos_xy is None:
                return dict(self._state)

            curr_id = nearest_node_to_xy(snap_dr.pos_xy, self.indoor_map.locations, floor=self.floor)
            pos_xyz = [snap_dr.pos_xy[0], snap_dr.pos_xy[1], 0.0]
            dev_report = self._state.get("deviation")
            audio_event = "idle"
            if curr_id and self._active_plan and self._active_plan.get("found"):
                dev_report = evaluate_live_navigation_progress(
                    self.indoor_map,
                    self._active_plan["route"],
                    self.destination_id,
                    pos_xyz,
                    curr_id,
                    algorithm=self.algorithm,
                    accessible_only=self.accessible_only,
                    avoid_stairs=self.avoid_stairs,
                    avoid_edges=self.avoid_edges,
                )
                if dev_report.get("plan"):
                    self._active_plan = dev_report["plan"]
                if dev_report["status"] == "arrived":
                    audio_event = "arrived"
                elif dev_report["deviated"]:
                    audio_event = "rerouted"

            rem_dist = dev_report.get("remaining_distance") if dev_report else self._state.get("remaining_distance")
            rem_label = (
                str(dev_report.get("remaining_label") or "")
                if dev_report
                else str(self._state.get("remaining_label") or "")
            )
            next_instr = (
                str(dev_report.get("next_instruction") or dev_report.get("message") or "")
                if dev_report
                else str(self._state.get("next_instruction") or "")
            )
            eta_text = self._state.get("eta_text", "")
            steps_text = self._state.get("steps_text", "")
            if rem_dist is not None:
                wm = estimate_walking_metrics(
                    float(rem_dist),
                    is_calibrated=self.indoor_map.is_scale_calibrated,
                    walking_speed_mps=self.walking_speed_mps,
                    profile=self.profile,
                    uk_shoe_size=self.uk_shoe_size,
                )
                eta_text = str(wm["eta_text"])
                steps_text = str(wm["steps_text"])

            self._state.update(
                {
                    "localized": True,
                    "status": f"Dead-Reckoning (+{snap_dr.unanchored_steps} steps, ~{snap_dr.estimated_drift_m}m drift)",
                    "location_id": curr_id or self._state.get("location_id"),
                    "location_name": (
                        self.indoor_map.locations[curr_id]["name"]
                        if curr_id in self.indoor_map.locations
                        else self._state.get("location_name")
                    ),
                    "position_xyz": pos_xyz,
                    "user_pos_xy": snap_dr.pos_xy,
                    "heading_deg": snap_dr.heading_deg,
                    "plan": self._active_plan,
                    "deviation": dev_report,
                    "remaining_distance": rem_dist,
                    "remaining_label": rem_label,
                    "eta_text": eta_text,
                    "steps_text": steps_text,
                    "next_instruction": next_instr,
                    "route_status": str(dev_report.get("status") if dev_report else self._state.get("route_status")),
                    "audio_event": audio_event,
                    "dr_mode": snap_dr.mode,
                    "dr_drift_m": snap_dr.estimated_drift_m,
                }
            )
            return dict(self._state)

    def render_hud_frame(self, frame_rgb: np.ndarray) -> np.ndarray:
        with self._lock:
            snap = dict(self._state)
            doors = list(self._last_doors)
        return draw_realtime_nav_hud(frame_rgb, snap, doors=doors, indoor_map=self.indoor_map)


def render_realtime_webrtc_navigator(
    controller: RealtimeNavigationController,
    key: str = "realtime-indoor-navigator",
    use_detection: bool = False,
    confidence: float = 0.35,
    facing_mode: str = "environment",
    desired_playing_state: bool | None = True,
):
    """Stream browser webcam continuously through RealtimeNavigationController with live HUD."""
    try:
        import av
        from streamlit_webrtc import webrtc_streamer
    except ImportError as exc:
        raise RuntimeError("Install streamlit-webrtc and av to stream live browser video.") from exc

    def video_frame_callback(frame):
        bgr = frame.to_ndarray(format="bgr24")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        controller.process_frame(
            rgb, force=False, run_obstacles=True, run_doors=True, use_detection=use_detection, confidence=confidence
        )
        hud_rgb = controller.render_hud_frame(rgb)
        out_bgr = cv2.cvtColor(hud_rgb, cv2.COLOR_RGB2BGR)
        return av.VideoFrame.from_ndarray(out_bgr, format="bgr24")

    return webrtc_streamer(
        key=f"{key}-{facing_mode}",
        video_frame_callback=video_frame_callback,
        rtc_configuration=get_webrtc_rtc_configuration(),
        media_stream_constraints=build_mobile_video_constraints(facing_mode),
        desired_playing_state=desired_playing_state,
        video_html_attrs={"autoPlay": True, "playsInline": True, "muted": True},
        async_processing=True,
    )
