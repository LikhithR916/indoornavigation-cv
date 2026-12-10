"""Bidirectional Streamlit component for interactive drag-and-drop 2D map editing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit.components.v1 as components

_COMPONENT_DIR = Path(__file__).resolve().parent
_map_editor_func = components.declare_component("indoor_map_editor", path=str(_COMPONENT_DIR))


def map_editor_canvas(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    occupancy: dict[str, Any] | None = None,
    key: str = "admin_map_editor",
) -> dict[str, Any] | None:
    """Render interactive drag/connect map editor and return latest user edit action."""
    return _map_editor_func(
        nodes=nodes,
        edges=edges,
        occupancy=occupancy,
        key=key,
        default=None,
    )
