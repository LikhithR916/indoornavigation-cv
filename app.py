"""Main Streamlit application entrypoint for the AI-Powered Indoor Navigation System."""

from __future__ import annotations

import streamlit as st

from config import CONFIG
from modules.jobs import JobManager
from modules.pipeline import COCO_CLASSES, DEFAULT_OBSTACLE_CLASSES
from modules.storage import StorageManager
from modules.ui_mapping import render_video_mapping_page
from modules.ui_pages import (
    render_admin_dashboard,
    render_analytics_history,
    render_indoor_navigation,
    render_map_manager,
    render_obstacle_avoidance,
    render_settings,
    render_user_available_maps,
)

st.set_page_config(
    page_title="IndoorNav AI — Indoor Navigation System",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
    :root {
        --navy: #0F294A;
        --royal: #1D4ED8;
        --royal-hover: #1E40AF;
        --light-blue: #EFF6FF;
        --sky-border: #BFDBFE;
        --surface: #FFFFFF;
        --canvas: #F8FAFC;
        --muted: #475569;
    }
    .stApp {
        background: linear-gradient(180deg, #F0F6FF 0%, #F8FAFC 38%, #FFFFFF 100%);
        color: var(--navy);
        font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    }
    .block-container, [data-testid="stMainBlockContainer"] {
        padding-top: 1.25rem;
        padding-left: 1.8rem;
        padding-right: 1.8rem;
        max-width: 1540px;
    }
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #DBEAFE;
    }
    h1, h2, h3, h4 {
        color: var(--navy) !important;
        letter-spacing: -0.015em;
    }
    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--sky-border);
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 4px 14px rgba(15, 41, 74, 0.05);
        transition: transform 0.16s ease, box-shadow 0.16s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 22px rgba(29, 78, 216, 0.10);
    }
    [data-testid="stMetricValue"] {
        color: var(--royal) !important;
        font-weight: 700 !important;
    }
    [data-testid="stTabs"] button {
        font-weight: 600;
        color: var(--muted);
    }
    [data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--royal) !important;
        border-bottom-color: var(--royal) !important;
    }
    .stButton > button[kind="primary"],
    [data-testid="stFormSubmitButton"] > button[kind="primary"],
    [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] {
        background: linear-gradient(135deg, #1D4ED8 0%, #2563EB 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(29, 78, 216, 0.22);
        transition: all 0.16s ease;
    }
    .stButton > button[kind="primary"] *,
    [data-testid="stFormSubmitButton"] > button[kind="primary"] *,
    [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] * {
        color: #FFFFFF !important;
    }
    .stButton > button[kind="primary"]:hover,
    [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover,
    [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"]:hover {
        background: linear-gradient(135deg, #1E40AF 0%, #1D4ED8 100%) !important;
        color: #FFFFFF !important;
        transform: translateY(-1px);
    }
    .stButton > button:not([kind="primary"]),
    .stDownloadButton > button,
    [data-testid="stFormSubmitButton"] > button:not([kind="primary"]):not([kind="primaryFormSubmit"]) {
        background: #FFFFFF !important;
        color: #0F294A !important;
        border: 1px solid var(--sky-border) !important;
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.15s ease;
    }
    .stButton > button:not([kind="primary"]) *,
    .stDownloadButton > button *,
    [data-testid="stFormSubmitButton"] > button:not([kind="primary"]):not([kind="primaryFormSubmit"]) * {
        color: #0F294A !important;
    }
    .stButton > button:not([kind="primary"]):hover,
    .stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:not([kind="primary"]):not([kind="primaryFormSubmit"]):hover {
        background: var(--light-blue) !important;
        border-color: var(--royal) !important;
        color: var(--royal) !important;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F294A 0%, #1D4ED8 68%, #2563EB 100%);
        color: #FFFFFF;
        border-radius: 18px;
        padding: 26px 30px;
        margin-bottom: 22px;
        box-shadow: 0 10px 28px rgba(15, 41, 74, 0.14);
    }
    .hero-banner h1, .hero-banner h2, .hero-banner p {
        color: #FFFFFF !important;
        margin: 0;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #E0F2FE;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 999px;
        margin-bottom: 10px;
    }
    .role-card {
        background: #FFFFFF;
        border: 1.5px solid #BFDBFE;
        border-radius: 16px;
        padding: 24px 26px;
        box-shadow: 0 6px 20px rgba(15, 41, 74, 0.06);
        transition: border-color 0.18s ease, box-shadow 0.18s ease, transform 0.18s ease;
        margin-bottom: 12px;
    }
    .role-card:hover {
        border-color: #1D4ED8;
        box-shadow: 0 12px 28px rgba(29, 78, 216, 0.12);
        transform: translateY(-2px);
    }
    .role-pill {
        display: inline-block;
        background: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        padding: 3px 10px;
        letter-spacing: 0.04em;
        margin-bottom: 10px;
    }
    .status-card {
        background: #FFFFFF;
        border: 1px solid #DBEAFE;
        border-radius: 14px;
        padding: 18px 20px;
        line-height: 1.6;
        box-shadow: 0 4px 12px rgba(15, 41, 74, 0.04);
    }
    .map-card {
        background: #FFFFFF;
        border: 1px solid #BFDBFE;
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 4px 14px rgba(15, 41, 74, 0.05);
        margin-bottom: 14px;
    }
    .cue-banner {
        background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%);
        border-left: 5px solid #1D4ED8;
        border-radius: 12px;
        padding: 14px 18px;
        color: #0F294A;
        font-weight: 600;
        margin-bottom: 12px;
    }
    .small-note {
        color: #64748B;
        font-size: 0.88rem;
    }
    @media (max-width: 768px) {
        .block-container { padding-top: 0.75rem; padding-left: 0.7rem; padding-right: 0.7rem; }
        .stButton > button, .stDownloadButton > button {
            min-height: 44px;
            font-size: 0.95rem;
        }
        [data-testid="stMetric"] { padding: 12px; }
        .hero-banner { padding: 18px 18px; }
        h1 { font-size: 1.45rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_storage() -> StorageManager:
    return StorageManager()


@st.cache_resource(show_spinner=False)
def get_job_manager() -> JobManager:
    return JobManager(max_workers=2)


storage = get_storage()
jobs = get_job_manager()


def _render_role_landing() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">VISION-BASED INDOOR NAVIGATION SUITE</div>
            <h1 style="font-size:2.0rem;font-weight:700;margin-bottom:6px;">IndoorNav AI Navigation System</h1>
            <p style="font-size:1.0rem;opacity:0.92;">
                Video-to-2D/3D indoor mapping with ORB/RANSAC camera pose estimation, YOLO landmark & obstacle detection,
                interactive graph editing, and real-time A* shortest-path guidance.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "**Academic Demonstration Mode:** Role selection is enabled without passwords for fast demonstration. "
        "Admin and User workspaces remain cleanly separated, and backend Argon2id authentication (`modules/auth.py`) "
        "is preserved for production deployment."
    )

    c_admin, c_user = st.columns(2, gap="large")
    with c_admin:
        st.markdown(
            """
            <div class="role-card">
                <div class="role-pill">ADMIN WORKSPACE</div>
                <h3 style="margin-top:0;margin-bottom:8px;">Map Builder & Building Manager</h3>
                <p style="color:#475569;font-size:0.94rem;margin-bottom:14px;">
                    Build, calibrate, edit, and publish indoor navigation maps from smartphone walkthrough videos.
                </p>
                <ul style="color:#0F294A;font-size:0.92rem;line-height:1.7;padding-left:18px;margin-bottom:4px;">
                    <li>Upload & preview mobile walkthrough videos</li>
                    <li>Generate 2D floor maps via ORB, RANSAC & Structure-from-Motion</li>
                    <li>Edit rooms, doorways, edges & coordinates interactively</li>
                    <li>Save, manage, export & publish maps for visitors</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Enter Admin Workspace", type="primary", width="stretch", key="enter_admin_btn"):
            st.session_state["demo_role"] = "admin"
            st.session_state["active_page"] = "Admin Dashboard"
            st.rerun()

    with c_user:
        st.markdown(
            """
            <div class="role-card">
                <div class="role-pill">USER WORKSPACE</div>
                <h3 style="margin-top:0;margin-bottom:8px;">Visitor Wayfinding & Live Guidance</h3>
                <p style="color:#475569;font-size:0.94rem;margin-bottom:14px;">
                    Navigate published indoor buildings using vision-assisted localization and shortest-path A* routing.
                </p>
                <ul style="color:#0F294A;font-size:0.92rem;line-height:1.7;padding-left:18px;margin-bottom:4px;">
                    <li>Browse published building & floor maps</li>
                    <li>Search rooms/facilities & compute shortest A* paths</li>
                    <li>Start, Pause, Resume & Stop live navigation</li>
                    <li>Access live camera with YOLO obstacle warnings & turn cues</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Enter User Workspace", type="primary", width="stretch", key="enter_user_btn"):
            st.session_state["demo_role"] = "user"
            st.session_state["active_page"] = "Available Indoor Maps"
            st.rerun()
    st.stop()


demo_role: str | None = st.session_state.get("demo_role")
if demo_role not in {"admin", "user"}:
    _render_role_landing()
assert demo_role is not None
actor_role = demo_role

# Admin sees all environments (Draft + Published); User sees Published environments only
environments = storage.list_environments(published_only=(actor_role == "user"))

with st.sidebar:
    role_title = "Admin Workspace" if actor_role == "admin" else "User Navigation"
    st.markdown(
        f"""
        <div style="background:#EFF6FF;border:1px solid #BFDBFE;border-radius:12px;padding:12px 14px;margin-bottom:10px;">
            <div style="font-size:0.72rem;font-weight:700;color:#1D4ED8;letter-spacing:0.05em;">ACTIVE ROLE</div>
            <div style="font-size:1.02rem;font-weight:700;color:#0F294A;">{role_title}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Switch Role / Home", width="stretch"):
        st.session_state.pop("demo_role", None)
        st.session_state.pop("active_page", None)
        st.session_state.pop("_last_radio_page", None)
        st.session_state.pop("sidebar_nav_radio", None)
        st.rerun()

    st.divider()
    st.markdown("#### Navigation Menu")
    if actor_role == "admin":
        nav_pages = [
            "Admin Dashboard",
            "Upload Video & Generate Map",
            "Interactive Map Editor",
            "Saved & Published Maps",
            "Analytics & History",
            "Settings",
        ]
    else:
        nav_pages = [
            "Available Indoor Maps",
            "Indoor Navigation",
            "Live Camera & Object Detection",
            "Analytics & History",
        ]

    cur_page = st.session_state.get("active_page")
    if cur_page not in nav_pages:
        cur_page = nav_pages[0]
        st.session_state["active_page"] = cur_page

    # Sync sidebar radio whenever another button programmatically updates active_page
    if cur_page != st.session_state.get("_last_radio_page"):
        st.session_state["sidebar_nav_radio"] = cur_page

    page = st.radio(
        "Workspace Menu",
        nav_pages,
        index=nav_pages.index(cur_page),
        label_visibility="collapsed",
        key="sidebar_nav_radio",
    )
    st.session_state["active_page"] = page
    st.session_state["_last_radio_page"] = page

    st.divider()
    st.markdown("#### Active Building Map")
    active_env = None
    if environments:
        env_map = {env["environment_id"]: env for env in environments}
        env_ids = list(env_map.keys())
        default_idx = 0
        saved_id = st.session_state.get("selected_env_id")
        if saved_id in env_ids:
            default_idx = env_ids.index(saved_id)
        chosen_id = st.selectbox(
            "Select Building",
            env_ids,
            index=default_idx,
            format_func=lambda eid: (
                f"{env_map[eid]['name']} ({'Published' if env_map[eid].get('is_published') else 'Draft'})"
                if actor_role == "admin"
                else f"{env_map[eid]['name']} ({env_map[eid]['building_type']})"
            ),
        )
        st.session_state["selected_env_id"] = chosen_id
        active_env = env_map[chosen_id]
    else:
        st.info("No published maps available yet." if actor_role == "user" else "No maps created yet.")

    st.divider()
    st.markdown("#### Computer Vision Settings")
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
        "YOLO weights",
        ["yolov8n.pt", "yolo11n.pt"],
        help="Uses YOLOv8 / YOLO11 pretrained weights for indoor object & landmark warnings.",
    )

    if actor_role == "admin":
        with st.expander("Advanced Vision & Grid"):
            use_segmentation = st.toggle("Semantic free-space (SegFormer)", value=False)
            use_depth = st.toggle("Relative depth (Depth Anything)", value=False)
            local_algorithm = st.selectbox("Local Grid Planner", ["A*", "Dijkstra"])
            grid_rows = st.slider("Grid rows", 16, 64, CONFIG.grid_rows, 4)
            grid_cols = st.slider("Grid columns", 16, 80, CONFIG.grid_cols, 4)
            diagonal = st.toggle("Allow diagonal grid moves", value=True)
    else:
        use_segmentation = False
        use_depth = False
        local_algorithm = "A*"
        grid_rows = CONFIG.grid_rows
        grid_cols = CONFIG.grid_cols
        diagonal = True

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

header_tag = "Admin Control Center" if actor_role == "admin" else "Visitor Indoor Navigation"
st.markdown(
    f"""
    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;
                background:#FFFFFF;border:1px solid #DBEAFE;border-radius:14px;padding:14px 20px;margin-bottom:14px;
                box-shadow:0 3px 12px rgba(15,41,74,0.04);">
        <div>
            <span style="font-size:0.74rem;font-weight:700;color:#1D4ED8;letter-spacing:0.05em;">{header_tag.upper()}</span>
            <h2 style="margin:2px 0 0 0;font-size:1.35rem;">{page}</h2>
        </div>
        <div style="font-size:0.85rem;color:#475569;">
            Active Map: <b style="color:#0F294A;">{active_env['name'] if active_env else 'None selected'}</b>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if actor_role == "admin":
    if page == "Admin Dashboard":
        render_admin_dashboard(storage, active_env)
    elif page == "Upload Video & Generate Map":
        render_video_mapping_page(storage, jobs, active_env, actor_role)
    elif page == "Interactive Map Editor":
        render_map_manager(storage, active_env, actor_role=actor_role, default_tab=2)
    elif page == "Saved & Published Maps":
        render_map_manager(storage, active_env, actor_role=actor_role, default_tab=0)
    elif page == "Analytics & History":
        render_analytics_history(storage, active_env, vision_settings)
    elif page == "Settings":
        render_settings(storage, vision_settings, actor_role=actor_role)
else:
    if page == "Available Indoor Maps":
        render_user_available_maps(storage)
    elif page == "Indoor Navigation":
        render_indoor_navigation(storage, active_env, vision_settings)
    elif page == "Live Camera & Object Detection":
        render_obstacle_avoidance(vision_settings)
    elif page == "Analytics & History":
        render_analytics_history(storage, active_env, vision_settings)
