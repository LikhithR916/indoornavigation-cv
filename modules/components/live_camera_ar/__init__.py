"""Bidirectional Streamlit component rendering an instant 60 FPS HTML5 camera stream with AR navigation HUD."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit.components.v1 as components

_COMPONENT_DIR = Path(__file__).resolve().parent
_live_camera_ar_func = components.declare_component("live_camera_ar", path=str(_COMPONENT_DIR))


def live_camera_ar_view(
    destination_name: str = "",
    location_name: str = "Searching...",
    route_status: str = "idle",
    next_instruction: str = "Select destination & start/anchor route",
    remaining_label: str = "",
    eta_text: str = "",
    steer_deg: float = 0.0,
    localized: bool = False,
    confidence: float = 0.0,
    safety_severity: str = "clear",
    scan_badge: str = "",
    facing_mode: str = "environment",
    paused: bool = False,
    auto_capture: bool = True,
    capture_interval_ms: int = 2000,
    waypoints: list[dict[str, Any]] | None = None,
    user_pos: list[float] | tuple[float, float] | None = None,
    user_heading: float = 0.0,
    minimap: dict[str, Any] | None = None,
    key: str = "live_camera_ar_hud",
) -> dict[str, Any] | None:
    """Render live HTML5 getUserMedia camera feed with true multi-segment AR path, pin, and frame snap."""
    return _live_camera_ar_func(
        destination_name=destination_name,
        location_name=location_name,
        route_status=route_status,
        next_instruction=next_instruction,
        remaining_label=remaining_label,
        eta_text=eta_text,
        steer_deg=float(steer_deg),
        localized=bool(localized),
        confidence=float(confidence),
        safety_severity=safety_severity,
        scan_badge=scan_badge,
        facing_mode=facing_mode,
        paused=bool(paused),
        auto_capture=bool(auto_capture),
        capture_interval_ms=int(capture_interval_ms),
        waypoints=waypoints or [],
        user_pos=list(user_pos) if user_pos is not None else None,
        user_heading=float(user_heading),
        minimap=minimap,
        key=key,
        default=None,
    )
