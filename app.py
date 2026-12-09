"""Main Streamlit application entrypoint for the AI-Powered Indoor Navigation System."""
from __future__ import annotations

import streamlit as st

from config import CONFIG
from modules.pipeline import COCO_CLASSES, DEFAULT_OBSTACLE_CLASSES
from modules.storage import StorageManager
from modules.ui_pages import (
    render_analytics_history,
    render_dashboard,
    render_indoor_navigation,
    render_map_manager,
    render_obstacle_avoidance,
    render_settings,
)

st.set_page_config(
    page_title="AI-Powered Indoor Navigation",
    page_icon="🧭",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: #0b1220; color: #e5edf7; }
    .block-container { padding-top: 1.4rem; max-width: 1520px; }
    [data-testid="stMetric"] {
        background: #111c2e;
        border: 1px solid #23324a;
        padding: 14px;
        border-radius: 12px;
    }
    [data-testid="stTabs"] button { font-weight: 650; }
    .status-card {
        background: #111c2e;
        border: 1px solid #23324a;
        border-radius: 14px;
        padding: 18px;
        line-height: 1.55;
    }
    .small-note { color: #9fb0c8; font-size: 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_storage() -> StorageManager:
    return StorageManager()


storage = get_storage()
environments = storage.list_environments()

st.title("AI-Powered Indoor Navigation System")
st.caption("Visual indoor localization, weighted map routing, and camera-based local obstacle avoidance.")

with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Workspace",
        [
            "Dashboard",
            "Navigate Indoor Map",
            "Local Obstacle Avoidance",
            "Environment & Map Manager",
            "Analytics & History",
            "Settings",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.subheader("Active Environment")
    active_env = None
    if environments:
        env_map = {env["environment_id"]: env for env in environments}
        env_ids = list(env_map.keys())
        default_idx = 0
        saved_id = st.session_state.get("selected_env_id")
        if saved_id in env_ids:
            default_idx = env_ids.index(saved_id)
        chosen_id = st.selectbox(
            "Building / Environment",
            env_ids,
            index=default_idx,
            format_func=lambda eid: f"{env_map[eid]['name']} ({env_map[eid]['building_type']})",
        )
        st.session_state["selected_env_id"] = chosen_id
        active_env = env_map[chosen_id]
    else:
        st.info("No environments registered yet. Create one in **Environment & Map Manager**.")

    st.divider()
    st.subheader("Obstacle Detection")
    use_detection = st.toggle("Enable YOLO detection", value=True)
    confidence = st.slider("Detection confidence", 0.05, 0.95, float(CONFIG.default_confidence), 0.05)
    filter_classes = st.toggle("Filter obstacle classes", value=True)
    selected_classes = st.multiselect(
        "Classes to keep",
        COCO_CLASSES,
        default=DEFAULT_OBSTACLE_CLASSES,
        disabled=not filter_classes,
    )
    model_name = st.selectbox(
        "YOLO model",
        ["yolo11n.pt", "yolov8n.pt"],
        help="Optional pretrained Ultralytics weights download on first use.",
    )

    st.divider()
    st.subheader("Optional Perception")
    use_segmentation = st.toggle("Semantic free-space (SegFormer)", value=False)
    use_depth = st.toggle("Relative depth (Depth Anything)", value=False)
    st.caption("Optional models require `requirements-vision.txt` and weights.")

    st.divider()
    st.subheader("Local Grid Planner")
    local_algorithm = st.selectbox("Grid algorithm", ["A*", "Dijkstra"])
    grid_rows = st.slider("Grid rows", 16, 64, CONFIG.grid_rows, 4)
    grid_cols = st.slider("Grid columns", 16, 80, CONFIG.grid_cols, 4)
    diagonal = st.toggle("Allow diagonal grid moves", value=True)

vision_settings = {
    "use_detection": use_detection,
    "confidence": confidence,
    "selected_classes": selected_classes if filter_classes else None,
    "model_name": model_name,
    "use_segmentation": use_segmentation,
    "use_depth": use_depth,
    "local_algorithm": local_algorithm,
    "grid_rows": grid_rows,
    "grid_cols": grid_cols,
    "diagonal": diagonal,
}

if page == "Dashboard":
    render_dashboard(storage, active_env)
elif page == "Navigate Indoor Map":
    render_indoor_navigation(storage, active_env, vision_settings)
elif page == "Local Obstacle Avoidance":
    render_obstacle_avoidance(vision_settings)
elif page == "Environment & Map Manager":
    render_map_manager(storage, active_env)
elif page == "Analytics & History":
    render_analytics_history(storage, active_env, vision_settings)
elif page == "Settings":
    render_settings(storage, vision_settings)
