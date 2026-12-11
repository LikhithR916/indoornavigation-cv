"""Streamlit page renderers for the AI-Powered Indoor Navigation System."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from config import BUILDING_TYPES, CONFIG, CONNECTION_TYPES, LOCATION_CATEGORIES
from modules import camera, pathfinding, visualization
from modules.audio_guidance import render_audio_guidance_html
from modules.components.live_camera_ar import live_camera_ar_view
from modules.components.map_editor import map_editor_canvas
from modules.dead_reckoning import render_mobile_sensor_hud_html
from modules.guidance import (
    build_turn_instructions,
    compute_heading_error_deg,
    estimate_walking_metrics,
    evaluate_live_navigation_progress,
    format_simple_cue,
)
from modules.indoor_map import IndoorMap
from modules.live_localizer import LiveCameraLocalizer
from modules.localization import LocalizationConfig, ORBVisualLocalizer, build_reference_records
from modules.ocr import get_ocr_backend
from modules.pipeline import (
    analyze_local_frame,
    check_runtime_capabilities,
)
from modules.qr_anchor import detect_qr_anchor
from modules.realtime_nav import (
    RealtimeNavigationController,
    _infer_turn_angle_deg,
    draw_realtime_nav_hud,
    render_realtime_webrtc_navigator,
)
from modules.scale import format_distance
from modules.security import validate_image_upload
from modules.slam.base import load_map_artifacts
from modules.storage import StorageManager
from modules.vis_2d import render_2d_map_html
from modules.vis_3d import render_3d_map_html


def _get_localizer() -> ORBVisualLocalizer:
    cfg_dict = st.session_state.get("loc_settings", {})
    cfg = LocalizationConfig(
        max_features=int(cfg_dict.get("max_features", CONFIG.orb_max_features)),
        lowe_ratio=float(cfg_dict.get("lowe_ratio", CONFIG.lowe_ratio)),
        min_good_matches=int(cfg_dict.get("min_good_matches", CONFIG.min_good_matches)),
        confidence_threshold=float(cfg_dict.get("confidence_threshold", CONFIG.localization_confidence_threshold)),
        use_clahe=bool(cfg_dict.get("use_clahe", True)),
    )
    return ORBVisualLocalizer(cfg)


@st.cache_data(max_entries=4, show_spinner=False)
def _cached_video_samples(data: bytes, suffix: str):
    return camera.sample_video_bytes(data, suffix, max_frames=160)


@st.cache_data(max_entries=16, show_spinner=False)
def _cached_slam_occ_payload(map_id: str, updated_at: str, map_dir: str) -> dict[str, Any] | None:
    """Cache serialized 2D occupancy grid payload keyed by immutable SLAM map version."""
    _ = (map_id, updated_at)
    try:
        sm = load_map_artifacts(map_dir)
    except Exception:
        return None
    if not sm.occupancy_grid or sm.occupancy_grid.get("grid") is None:
        return None
    g = np.asarray(sm.occupancy_grid["grid"], dtype=np.uint8)
    return {
        "rows": int(g.shape[0]),
        "cols": int(g.shape[1]),
        "origin": [float(sm.occupancy_grid["origin_xy"][0]), float(sm.occupancy_grid["origin_xy"][1])],
        "res": float(sm.occupancy_grid["resolution_m"]),
        "data": g.flatten().tolist(),
    }


@st.cache_data(max_entries=12, show_spinner=False)
def _cached_env_preview_png(env_id: str, updated_at: str, db_path: str, env_name: str) -> bytes | None:
    """Cache static floor preview PNG bytes keyed by environment updated_at to avoid CPU matplotlib reruns."""
    _ = updated_at
    tmp_storage = StorageManager(db_path=db_path)
    imap = tmp_storage.load_indoor_map(env_id)
    if not imap.locations:
        return None
    fig = visualization.indoor_map_figure(imap, title=f"{env_name} Preview")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _capture_frame_input(
    key_prefix: str,
    allow_webrtc: bool = False,
    webrtc_settings: dict[str, Any] | None = None,
) -> tuple[np.ndarray | None, str]:
    options = ["Upload image", "Take a photo", "Webcam snapshot", "Video file"]
    if allow_webrtc:
        options.append("Live webcam")
    source = st.radio("Input source", options, horizontal=True, key=f"{key_prefix}_source")
    frame_rgb: np.ndarray | None = None
    frame_label = ""

    if source == "Upload image":
        uploaded = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            key=f"{key_prefix}_img_upload",
        )
        if uploaded is not None:
            try:
                frame_rgb = camera.image_from_bytes(uploaded.getvalue())
                frame_label = uploaded.name
            except ValueError as exc:
                st.error(str(exc))

    elif source == "Take a photo":
        st.caption(
            "Allow browser camera access when prompted. If camera access is denied or unavailable, "
            "switch to **Upload image**, **Video file**, or **Manual Starting Location**."
        )
        photo = st.camera_input("Capture a camera image", key=f"{key_prefix}_cam_input")
        if photo is not None:
            try:
                frame_rgb = camera.image_from_bytes(photo.getvalue())
                frame_label = "Browser camera photo"
            except ValueError as exc:
                st.error(str(exc))

    elif source == "Webcam snapshot":
        col_idx, col_btn = st.columns([1, 2])
        camera_index = col_idx.selectbox(
            "Camera index",
            range(4),
            index=0,
            key=f"{key_prefix}_cam_idx",
            help="Try another index if your default webcam is busy or unavailable.",
        )
        state_key = f"{key_prefix}_webcam_frame"
        if col_btn.button("Capture webcam frame", key=f"{key_prefix}_webcam_btn"):
            try:
                st.session_state[state_key] = camera.capture_webcam(int(camera_index))
            except RuntimeError as exc:
                st.error(str(exc))
        if state_key in st.session_state:
            frame_rgb = st.session_state[state_key]
            frame_label = f"Webcam device {camera_index}"

    elif source == "Video file":
        video = st.file_uploader(
            "Choose a prerecorded video",
            type=["mp4", "mov", "avi", "mkv", "webm"],
            key=f"{key_prefix}_video_upload",
        )
        if video is not None:
            try:
                samples = _cached_video_samples(video.getvalue(), video.name.rsplit(".", 1)[-1].lower())
                if samples:
                    idx = st.slider(
                        "Select video frame",
                        0,
                        len(samples) - 1,
                        0,
                        key=f"{key_prefix}_video_slider",
                        help="Step through frames to update localization and obstacle detection.",
                    )
                    sec, bgr = samples[idx]
                    frame_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    frame_label = f"{video.name} · {sec:.1f}s"
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))

    elif source == "Live webcam" and allow_webrtc:
        ws = webrtc_settings or {}
        if camera.webrtc_available():
            st.caption("Allow camera access in your browser. Live mode draws YOLO detections when installed.")
            try:
                camera.render_live_webrtc(
                    confidence=float(ws.get("confidence", CONFIG.default_confidence)),
                    camera_index=0,
                    enabled=bool(ws.get("use_detection", True)),
                    model_name=str(ws.get("model_name", CONFIG.yolo_model)),
                    classes=ws.get("selected_classes"),
                )
            except RuntimeError as exc:
                st.error(str(exc))
        else:
            st.warning(
                "Continuous browser streaming is optional (`pip install -r requirements-live.txt`). "
                "Upload image, Take a photo, Webcam snapshot, and Video file work without it."
            )

    return frame_rgb, frame_label


def _render_local_analysis_tabs(result: dict[str, Any]) -> None:
    for warning in result["warnings"]:
        st.warning(warning)
    st.info(
        f"Local free-space source: **{result['free_space']['source']}**. "
        "Local camera frames evaluate immediate obstacle avoidance only, separate from the building graph."
    )
    tabs = st.tabs(["Object detection", "Segmentation & depth", "Free space & grid", "Local path overlay"])
    with tabs[0]:
        st.image(
            visualization.draw_detections(result["frame"], result["detections"]["detections"]),
            caption=f"{result['detections']['model']} · {result['detections']['total']} object(s)",
            width="stretch",
        )
        if result["detections"]["counts"]:
            st.dataframe(
                pd.DataFrame([{"Class": k, "Count": v} for k, v in result["detections"]["counts"].items()]),
                hide_index=True,
                width="stretch",
            )
        elif result["detections"]["model"] == "disabled":
            st.caption("YOLO detection is disabled or optional vision dependencies are not installed.")
    with tabs[1]:
        c1, c2 = st.columns(2)
        if result["segmentation"] is not None:
            c1.image(
                visualization.segmentation_overlay(result["frame"], result["segmentation"]),
                caption="SegFormer semantic classes",
                width="stretch",
            )
        else:
            c1.info(
                "Segmentation is unavailable or disabled. Enable it in the sidebar when `requirements-vision.txt` is installed."
            )
        if result["depth"] is not None:
            c2.image(
                visualization.depth_visualization(result["depth"]),
                caption="Relative proximity (brighter = nearer estimate, not metres)",
                width="stretch",
            )
        else:
            c2.info("Relative depth is unavailable or disabled.")
    with tabs[2]:
        overlay = visualization.free_space_overlay(
            result["frame"], result["free_space"]["walkable_mask"], result["free_space"]["blocked_mask"]
        )
        st.image(overlay, caption="Green = candidate walkable area · Red = blocked/unknown area", width="stretch")
        fig = visualization.occupancy_figure(result["free_space"]["occupancy"], result["path"])
        st.pyplot(fig)
        plt.close(fig)
    with tabs[3]:
        st.image(
            visualization.draw_navigation_path(
                result["frame"], result["free_space"]["occupancy"], result["path"], result["start"], result["goal"]
            ),
            caption="Estimated local path in the camera occupancy grid",
            width="stretch",
        )
        st.write(f"**Local status:** {result['status']['alert']}")
        st.write(" → ".join(result["steps"]))


def render_admin_dashboard(storage: StorageManager, active_env: dict[str, Any] | None) -> None:
    st.subheader("Admin Overview & Map Analytics")
    caps = check_runtime_capabilities()
    envs = storage.list_environments()
    stats = storage.get_admin_overview_stats()
    videos = storage.list_walkthrough_videos()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Maps Generated / Saved", stats["environments"], delta=f"{stats['slam_maps']} SLAM 3D maps")
    m2.metric("Published for Users", stats["published_environments"])
    m3.metric("Walkthrough Videos", stats["videos_uploaded"])
    m4.metric("Indoor Locations", stats["locations"], delta=f"{stats['connections']} connections")

    st.divider()
    col_l, col_r = st.columns([1.25, 1], gap="large")
    with col_l:
        st.markdown("#### Saved & Recently Generated Maps")
        if envs:
            env_rows = []
            for ev in envs:
                sm = storage.get_environment_summary(ev["environment_id"])
                s_maps = storage.list_slam_maps(ev["environment_id"])
                env_rows.append(
                    {
                        "Map Name": ev["name"],
                        "Building": ev["building_type"],
                        "Status": "Published" if ev.get("is_published") else "Draft",
                        "Locations": sm["locations"],
                        "Connections": sm["connections"],
                        "SLAM Maps": len(s_maps),
                        "Updated": ev["updated_at"][:16].replace("T", " "),
                    }
                )
            st.dataframe(pd.DataFrame(env_rows), hide_index=True, width="stretch")

            qa1, qa2, qa3 = st.columns(3)
            if active_env is not None:
                is_pub = bool(active_env.get("is_published"))
                lbl = "Unpublish" if is_pub else "Publish Map"
                if qa1.button(lbl, type="primary" if not is_pub else "secondary", width="stretch"):
                    storage.publish_environment(active_env["environment_id"], not is_pub, actor_role="admin")
                    st.success(f"{'Published' if not is_pub else 'Unpublished'} **{active_env['name']}**.")
                    st.rerun()
            if qa2.button("Upload & Build", width="stretch"):
                st.session_state["active_page"] = "Upload Video & Generate Map"
                st.rerun()
            if qa3.button("Map Editor", width="stretch"):
                st.session_state["active_page"] = "Interactive Map Editor"
                st.rerun()
        else:
            st.info("No maps generated yet. Go to **Upload Video & Generate Map** to build your first indoor map.")

        if videos:
            st.markdown("#### Uploaded Walkthrough Videos")
            vdf = pd.DataFrame(videos)[["filename", "duration_s", "width", "height", "size_mb", "status", "created_at"]]
            vdf.columns = ["Filename", "Duration (s)", "Width", "Height", "Size (MB)", "Status", "Uploaded"]
            st.dataframe(vdf, hide_index=True, width="stretch")

    with col_r:
        st.markdown("#### Available Indoor Locations")
        if active_env is not None:
            locs = storage.list_locations(active_env["environment_id"])
            if locs:
                cat_counts = pd.Series([loc["category"] for loc in locs]).value_counts()
                fig, ax = plt.subplots(figsize=(5.5, 2.8))
                fig.patch.set_facecolor("#ffffff")
                ax.set_facecolor("#f8fafc")
                ax.barh(cat_counts.index.tolist(), cat_counts.values.tolist(), color="#1d4ed8")
                ax.set_xlabel("Nodes", color="#0f294a")
                ax.tick_params(colors="#334155", labelsize=8)
                for sp in ax.spines.values():
                    sp.set_color("#bfdbfe")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                st.dataframe(
                    pd.DataFrame(locs)[["name", "floor", "category", "node_source", "confirmed"]],
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.info(f"**{active_env['name']}** has no locations yet.")
        else:
            st.info("Select an active building map in the sidebar to inspect its nodes and chart.")

    st.divider()
    st.markdown("#### Vision & Mapping Engine Status")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("ORB + RANSAC", "Ready" if caps["opencv_orb"] else "Missing")
    k2.metric("SfM (pycolmap)", "Ready" if caps.get("pycolmap") else "Missing")
    k3.metric("Room OCR", "Ready" if (caps.get("ocr_easyocr") or caps.get("ocr_paddleocr")) else "Optional")
    k4.metric("YOLO Vision", "Ready" if caps["yolo"] else "Optional")
    k5.metric("Device", caps["device"])


render_dashboard = render_admin_dashboard


def render_user_available_maps(storage: StorageManager) -> None:
    st.subheader("Published Indoor Maps")
    st.caption("Select any published building map to launch turn-by-turn A* navigation and live camera guidance.")
    published = storage.list_environments(published_only=True)
    if not published:
        st.info(
            "No published indoor maps are available yet. Switch to the **Admin** role via **Switch Role / Home** "
            "to generate, review, and publish a map."
        )
        return

    cols = st.columns(2, gap="large")
    for idx, env in enumerate(published):
        env_id = env["environment_id"]
        summary = storage.get_environment_summary(env_id)
        locs = storage.list_locations(env_id)
        floors = sorted({str(loc["floor"]) for loc in locs}) or ["Ground"]
        slam_maps = storage.list_slam_maps(env_id)
        calibrated = any(m.get("is_scale_calibrated") for m in slam_maps)
        scale_lbl = "Metric (m)" if calibrated else "Relative units"
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="map-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                        <span style="font-size:1.1rem;font-weight:700;color:#0F294A;">{env['name']}</span>
                        <span style="background:#DBEAFE;color:#1D4ED8;font-size:0.75rem;font-weight:700;padding:3px 10px;border-radius:999px;">
                            AVAILABLE · PUBLISHED
                        </span>
                    </div>
                    <div style="color:#475569;font-size:0.88rem;margin-bottom:8px;">
                        <b>Building:</b> {env['building_type']} · <b>Floors:</b> {', '.join(floors)}<br/>
                        <b>Locations:</b> {summary['locations']} · <b>Paths:</b> {summary['connections']} · <b>Scale:</b> {scale_lbl}
                    </div>
                    <div style="color:#64748B;font-size:0.84rem;">
                        {env.get('description') or 'Ready for visual localization and A* shortest-path navigation.'}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            try:
                png_bytes = _cached_env_preview_png(env_id, str(env["updated_at"]), str(storage.db_path), env["name"])
                if png_bytes:
                    st.image(png_bytes, width="stretch")
            except Exception:
                pass
            if st.button("Start Navigation", key=f"user_start_nav_{env_id}", type="primary", width="stretch"):
                st.session_state["selected_env_id"] = env_id
                st.session_state["active_page"] = "Indoor Navigation"
                st.session_state["nav_session_state"] = "idle"
                st.session_state.pop("active_route_plan", None)
                st.session_state.pop("deviation_report", None)
                st.rerun()


def render_indoor_navigation(
    storage: StorageManager,
    active_env: dict[str, Any] | None,
    vision_settings: dict[str, Any],
) -> None:
    st.subheader("Indoor Localization & Route Navigation")
    if active_env is None:
        st.warning("No indoor environment is selected. Create one first in **Environment & Map Manager**.")
        return

    env_id = active_env["environment_id"]
    indoor_map = storage.load_indoor_map(env_id)
    locations = storage.list_locations(env_id)
    if not locations:
        st.warning(
            f"Environment **{active_env['name']}** has no locations yet. Add locations or build a SLAM map first."
        )
        return

    slam_maps = storage.list_slam_maps(env_id)
    ocr_records = storage.list_ocr_detections(env_id)
    ocr_by_node: dict[str, list[str]] = {}
    for rec in ocr_records:
        if rec.get("nearest_node_id") and rec.get("text"):
            ocr_by_node.setdefault(rec["nearest_node_id"], []).append(rec["text"])

    def _fmt_loc(lid: str) -> str:
        loc = next((item for item in locations if item["location_id"] == lid), None)
        if not loc:
            return lid
        signs = ocr_by_node.get(lid, [])
        sign_tag = f" · Sign: {', '.join(signs[:2])}" if signs else ""
        return f"{loc['name']} (Floor: {loc['floor']}){sign_tag}"

    loc_labels = {loc["location_id"]: _fmt_loc(loc["location_id"]) for loc in locations}
    loc_ids = list(loc_labels.keys())
    floors_available = ["All"] + sorted({str(loc["floor"]) for loc in locations})

    selected_slam_map = None
    selected_slam_meta = None
    if slam_maps:
        selected_slam_meta = slam_maps[0]
        if len(slam_maps) > 1:
            slam_by_id = {m["map_id"]: m for m in slam_maps}
            chosen_mid = st.selectbox(
                "Active SLAM Floor Map for 6-DoF Localization & 3D View",
                list(slam_by_id.keys()),
                format_func=lambda mid: f"Floor {slam_by_id[mid]['floor']} ({mid})",
                key="nav_slam_map_sel",
            )
            selected_slam_meta = slam_by_id[chosen_mid]
        try:
            selected_slam_map = storage.load_slam_map_result(selected_slam_meta["map_id"])
        except Exception:
            selected_slam_map = None

    unit_badge = "metres (calibrated)" if indoor_map.is_scale_calibrated else "relative units (uncalibrated)"
    st.caption(f"Distance Scale: **{unit_badge}** · Type in the destination dropdown to search rooms or OCR signs.")

    col_left, col_right = st.columns([1.0, 1.4], gap="large")

    with col_left:
        st.markdown("#### 1. Identify Current Location")
        loc_mode = st.radio(
            "Start position method",
            ["Visual Localization (Camera / Image)", "Live Camera Stream (Real-Time)", "Manual Starting Location"],
            horizontal=True,
            key="nav_loc_mode",
        )

        frame_rgb = None
        frame_label = ""
        rt_video_samples = None
        if loc_mode == "Visual Localization (Camera / Image)":
            frame_rgb, frame_label = _capture_frame_input("indoor_nav")
            if st.session_state.get("indoor_nav_source") == "Video file":
                vid_up = st.session_state.get("indoor_nav_video_upload")
                if vid_up is not None:
                    try:
                        rt_video_samples = _cached_video_samples(
                            vid_up.getvalue(), vid_up.name.rsplit(".", 1)[-1].lower()
                        )
                    except Exception:
                        rt_video_samples = None
                st.toggle(
                    "Real-Time Auto-Walk Playback (continuous route & HUD updates)",
                    value=False,
                    key="nav_realtime_video_play",
                    help="Automatically streams uploaded video frames in real time, updating localization, route, ETA, and voice/audio cues.",
                )
            if frame_rgb is not None and not st.session_state.get("nav_realtime_video_play"):
                st.image(frame_rgb, caption=f"Query input: {frame_label}", width="stretch")

        live_cam_section = st.container()

        st.markdown("#### 2. Select Destination & Planner")
        default_dest_idx = min(1, len(loc_ids) - 1)
        prev_dest = st.session_state.get("selected_destination_id")
        if prev_dest in loc_ids:
            default_dest_idx = loc_ids.index(prev_dest)

        dest_id = st.selectbox(
            "Destination (searchable)",
            loc_ids,
            index=default_dest_idx,
            format_func=lambda lid: loc_labels[lid],
            key="nav_dest_select",
        )
        st.session_state["selected_destination_id"] = dest_id

        manual_source_id = None
        if loc_mode == "Manual Starting Location":
            manual_source_id = st.selectbox(
                "Starting location",
                loc_ids,
                index=0,
                format_func=lambda lid: loc_labels[lid],
                key="nav_manual_src",
            )

        map_algo = st.selectbox(
            "Shortest-path solver",
            ["A*", "Dijkstra"],
            index=0,
            key="nav_map_algo",
            help="A* uses admissible Euclidean heuristic for shortest-distance routing.",
        )
        p1, p2 = st.columns(2)
        accessible_only = p1.toggle("Accessible only", value=False, key="nav_accessible_only")
        avoid_stairs = p2.toggle("Avoid stairs", value=False, key="nav_avoid_stairs")

        # Session controls: Start, Pause, Resume, Stop navigation
        nav_state = str(st.session_state.get("nav_session_state") or "idle")
        st.caption(f"Navigation Session: **{nav_state.upper()}**")
        ctrl1, ctrl2 = st.columns(2)
        if nav_state in {"idle", "stopped"}:
            if ctrl1.button("Start", type="primary", key="nav_ctrl_start", width="stretch"):
                st.session_state["nav_session_state"] = "active"
                st.rerun()
        elif nav_state == "active":
            if ctrl1.button("Pause", key="nav_ctrl_pause", width="stretch"):
                st.session_state["nav_session_state"] = "paused"
                st.rerun()
        else:
            if ctrl1.button("Resume", type="primary", key="nav_ctrl_resume", width="stretch"):
                st.session_state["nav_session_state"] = "active"
                st.rerun()
        if ctrl2.button("Stop", key="nav_ctrl_stop", disabled=(nav_state == "idle"), width="stretch"):
            st.session_state["nav_session_state"] = "stopped"
            st.session_state.pop("active_route_plan", None)
            st.session_state.pop("deviation_report", None)
            st.session_state["nav_realtime_video_play"] = False
            old_reader = st.session_state.pop("persistent_webcam_reader", None)
            if old_reader is not None:
                old_reader.release()
            rt_existing = st.session_state.get("realtime_ctrl")
            if rt_existing is not None:
                rt_existing.clear_navigation()
            st.rerun()
        if st.session_state.get("active_route_plan"):
            if st.button("Clear Navigation", key="nav_ctrl_clear", width="stretch"):
                st.session_state["nav_session_state"] = "idle"
                st.session_state.pop("active_route_plan", None)
                st.session_state.pop("deviation_report", None)
                st.session_state.pop("current_location_id", None)
                rt_existing = st.session_state.get("realtime_ctrl")
                if rt_existing is not None:
                    rt_existing.clear_navigation()
                st.rerun()

        all_conns = storage.list_connections(env_id)
        conn_labels = {
            (
                c["source_id"],
                c["target_id"],
            ): f"{loc_labels.get(c['source_id'], c['source_id'])} -> {loc_labels.get(c['target_id'], c['target_id'])}"
            for c in all_conns
        }
        disabled_pairs_sel = st.multiselect(
            "Temporarily closed / disabled paths (optional)",
            list(conn_labels.keys()),
            format_func=lambda pair: conn_labels[pair],
            key="nav_disabled_edges",
        )
        avoid_edges: set[tuple[str, str]] = set()
        for u, v in disabled_pairs_sel:
            avoid_edges.add((u, v))
            avoid_edges.add((v, u))

        # Keep synchronized RealtimeNavigationController in session_state
        walk_cfg = st.session_state.get("walk_settings", {})
        saved_pats = active_env.get("ocr_patterns_json")
        env_pats = json.loads(saved_pats) if saved_pats else None
        rt_key = (
            env_id,
            selected_slam_meta["map_id"] if selected_slam_meta else "manual",
            len(indoor_map.locations),
            len(indoor_map.connections),
        )
        rt_ctrl: RealtimeNavigationController | None = st.session_state.get("realtime_ctrl")
        if rt_ctrl is None or st.session_state.get("realtime_ctrl_key") != rt_key:
            try:
                ocr_be = get_ocr_backend("auto")
            except Exception:
                ocr_be = None
            refs = build_reference_records(storage, env_id, _get_localizer()) if selected_slam_map is None else []
            rt_ctrl = RealtimeNavigationController(
                indoor_map=indoor_map,
                destination_id=dest_id,
                slam_map=selected_slam_map,
                reference_records=refs,
                ocr_records=ocr_records,
                ocr_patterns=env_pats,
                ocr_backend=ocr_be,
                floor=selected_slam_meta["floor"] if selected_slam_meta else None,
                algorithm=map_algo,
                accessible_only=accessible_only,
                avoid_stairs=avoid_stairs,
                avoid_edges=avoid_edges,
                walking_speed_mps=float(walk_cfg.get("speed_mps", 0.80)),
                profile=str(walk_cfg.get("profile", "men")),
                uk_shoe_size=float(walk_cfg.get("uk_shoe_size", 8.0)),
            )
            st.session_state["realtime_ctrl"] = rt_ctrl
            st.session_state["realtime_ctrl_key"] = rt_key
        else:
            rt_ctrl.update_routing_target(
                destination_id=dest_id,
                algorithm=map_algo,
                accessible_only=accessible_only,
                avoid_stairs=avoid_stairs,
                avoid_edges=avoid_edges,
                walking_speed_mps=float(walk_cfg.get("speed_mps", 0.80)),
                profile=str(walk_cfg.get("profile", "men")),
                uk_shoe_size=float(walk_cfg.get("uk_shoe_size", 8.0)),
            )

        if loc_mode != "Live Camera Stream (Real-Time)":
            old_reader = st.session_state.pop("persistent_webcam_reader", None)
            if old_reader is not None:
                old_reader.release()

        with live_cam_section:
            if loc_mode == "Live Camera Stream (Real-Time)":
                st.info(
                    "Live camera tracking is active — select your destination right below to follow turn-by-turn cues."
                )
                if vision_settings.get("use_detection"):
                    st.caption(
                        "Tip: Uncheck **Enable YOLO detection** in the sidebar for faster CPU live tracking (~3-4 FPS)."
                    )
                rt_cam_src = st.radio(
                    "Real-time camera backend",
                    ["Instant Browser AR Camera (HTML5)", "Browser WebRTC Stream", "Local OpenCV Webcam Polling"],
                    horizontal=True,
                    key="nav_rt_cam_backend",
                )
                if rt_cam_src == "Instant Browser AR Camera (HTML5)":
                    old_reader = st.session_state.pop("persistent_webcam_reader", None)
                    if old_reader is not None:
                        old_reader.release()
                    ar_c1, ar_c2 = st.columns([1.4, 1.0])
                    cam_face = ar_c1.radio(
                        "Camera lens",
                        ["Rear Camera (environment)", "Front Camera (user)"],
                        horizontal=True,
                        key="nav_rt_ar_facing",
                    )
                    auto_cap = ar_c2.toggle(
                        "Auto-localize (2s)",
                        value=True,
                        key="nav_rt_ar_autocap",
                        help="Periodically sends a frame to run SLAM/ORB localization, OCR, QR, and YOLO checks.",
                    )
                    facing_mode = "user" if "Front" in cam_face else "environment"
                    snap_now = rt_ctrl.get_snapshot()
                    scan_txt = (
                        "SCAN SUCCESSFUL"
                        if snap_now.get("qr_payload")
                        else (
                            "POSITION LOCKED"
                            if snap_now.get("localized") and snap_now.get("confidence", 0.0) >= 0.65
                            else ""
                        )
                    )
                    dest_label = loc_labels.get(dest_id, str(snap_now.get("destination_name") or ""))
                    active_ar_plan = snap_now.get("plan") or (
                        st.session_state.get("active_route_plan")
                        if st.session_state.get("active_route_env_id") == env_id
                        else None
                    )
                    ar_route_ids = (
                        active_ar_plan.get("route", [])
                        if isinstance(active_ar_plan, dict) and active_ar_plan.get("found")
                        else []
                    )
                    ar_waypoints = [
                        {
                            "x": float(indoor_map.locations[lid]["x"]),
                            "y": float(indoor_map.locations[lid]["y"]),
                            "name": str(indoor_map.locations[lid].get("name") or lid),
                        }
                        for lid in ar_route_ids
                        if lid in indoor_map.locations
                        and indoor_map.locations[lid].get("x") is not None
                        and indoor_map.locations[lid].get("y") is not None
                    ]
                    ar_upos = snap_now.get("user_pos_xy") or st.session_state.get("user_pos_xy")
                    raw_ar_hdg = snap_now.get("heading_deg")
                    ar_hdg = (
                        float(raw_ar_hdg)
                        if raw_ar_hdg is not None
                        else float(st.session_state.get("user_heading_deg") or 0.0)
                    )
                    ar_event = live_camera_ar_view(
                        destination_name=str(indoor_map.locations.get(dest_id, {}).get("name") or dest_label),
                        location_name=str(snap_now.get("location_name") or snap_now.get("status") or "Searching..."),
                        route_status=str(
                            snap_now.get("route_status")
                            if snap_now.get("route_status") not in {None, "idle"}
                            else ("planned" if ar_waypoints else "idle")
                        ),
                        next_instruction=str(
                            snap_now.get("next_instruction") or "Point camera at hallway or anchor start below"
                        ),
                        remaining_label=str(snap_now.get("remaining_label") or ""),
                        eta_text=str(snap_now.get("eta_text") or ""),
                        steer_deg=_infer_turn_angle_deg(snap_now),
                        localized=bool(snap_now.get("localized")),
                        confidence=float(snap_now.get("confidence") or 0.0),
                        safety_severity=str((snap_now.get("safety") or {}).get("severity") or "clear"),
                        scan_badge=scan_txt,
                        facing_mode=facing_mode,
                        paused=(nav_state == "paused"),
                        auto_capture=bool(auto_cap),
                        capture_interval_ms=2000,
                        waypoints=ar_waypoints,
                        user_pos=ar_upos,
                        user_heading=float(ar_hdg),
                        key=f"live_ar_cam_{env_id}",
                    )
                    if isinstance(ar_event, dict) and ar_event.get("image_b64"):
                        ev_seq = int(ar_event.get("seq") or 0)
                        if ev_seq and ev_seq != int(st.session_state.get("last_ar_cam_seq") or 0):
                            st.session_state["last_ar_cam_seq"] = ev_seq
                            try:
                                cap_rgb = camera.decode_base64_rgb(str(ar_event["image_b64"]))
                                snap_upd = rt_ctrl.process_frame(
                                    cap_rgb,
                                    force=True,
                                    run_obstacles=True,
                                    run_doors=True,
                                    use_detection=vision_settings["use_detection"],
                                    confidence=vision_settings["confidence"],
                                )
                                if snap_upd.get("localized") and snap_upd.get("location_id"):
                                    st.session_state["current_location_id"] = snap_upd["location_id"]
                                    st.session_state["user_pos_xy"] = snap_upd["user_pos_xy"]
                                    st.session_state["user_heading_deg"] = snap_upd["heading_deg"]
                                    if snap_upd.get("plan"):
                                        st.session_state["active_route_plan"] = snap_upd["plan"]
                                        st.session_state["active_route_env_id"] = env_id
                                    if snap_upd.get("deviation") is not None:
                                        st.session_state["deviation_report"] = snap_upd["deviation"]
                                if snap_upd.get("local_analysis"):
                                    st.session_state["last_local_check"] = snap_upd["local_analysis"]
                            except Exception as exc:
                                st.warning(f"Live frame check skipped: {exc}")
                elif rt_cam_src == "Browser WebRTC Stream":
                    old_reader = st.session_state.pop("persistent_webcam_reader", None)
                    if old_reader is not None:
                        old_reader.release()
                    cam_face = st.radio(
                        "Phone / Browser camera lens",
                        ["Rear Camera (environment)", "Front Camera (user)"],
                        horizontal=True,
                        key="nav_rt_facing",
                    )
                    facing_mode = "user" if "Front" in cam_face else "environment"
                    if camera.webrtc_available():
                        should_play = nav_state not in {"paused", "stopped"}
                        webrtc_ctx = render_realtime_webrtc_navigator(
                            rt_ctrl,
                            key=f"rt_nav_{env_id}",
                            use_detection=vision_settings["use_detection"],
                            confidence=vision_settings["confidence"],
                            facing_mode=facing_mode,
                            desired_playing_state=should_play,
                        )
                        if webrtc_ctx is not None and not webrtc_ctx.state.playing and should_play:
                            st.caption(
                                "Waiting for browser camera access: click **Allow** if prompted (or click **START** above). "
                                "In an embedded preview pane or HTTP phone link, open Chrome/Edge at `localhost:8501` "
                                "(or HTTPS mobile launcher) or switch below."
                            )
                            components.html(
                                """
                                <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;background:#EFF6FF;
                                            border:1px solid #BFDBFE;border-radius:10px;padding:8px 10px;font-family:Segoe UI,sans-serif;">
                                  <button onclick="(async ()=>{
                                      const s=document.getElementById('cam_perm_msg');
                                      if(!navigator.mediaDevices||!navigator.mediaDevices.getUserMedia){
                                          s.style.color='#B91C1C';
                                          s.textContent='Blocked: open http://localhost:8501 in Chrome/Edge or use HTTPS (start_mobile_https.py).';
                                          return;
                                      }
                                      try{
                                          const strm=await navigator.mediaDevices.getUserMedia({video:true});
                                          strm.getTracks().forEach(t=>t.stop());
                                          s.style.color='#15803D';
                                          s.textContent='Camera permission GRANTED — click START / reload above.';
                                      }catch(e){
                                          s.style.color='#B91C1C';
                                          s.textContent='Camera error ('+(e.name||'Error')+'): '+(e.message||'Allow camera in browser/OS Settings.');
                                      }
                                  })()" style="background:#1D4ED8;color:#fff;border:none;border-radius:8px;padding:6px 10px;
                                               font-size:12px;font-weight:600;cursor:pointer;">
                                    Test / Request Camera Permission
                                  </button>
                                  <span id="cam_perm_msg" style="font-size:12px;color:#0F294A;">Click to trigger browser camera prompt.</span>
                                </div>
                                """,
                                height=66,
                            )

                            def _switch_to_opencv_cam() -> None:
                                st.session_state["nav_rt_cam_backend"] = "Local OpenCV Webcam Polling"

                            st.button(
                                "Switch to Laptop Webcam (OpenCV)",
                                key="nav_switch_opencv_btn",
                                on_click=_switch_to_opencv_cam,
                                width="stretch",
                            )
                    else:
                        st.warning("`streamlit-webrtc` / `av` not installed; switch to Local OpenCV Webcam Polling.")
                else:
                    st.number_input("Webcam index", min_value=0, max_value=5, value=0, step=1, key="nav_rt_cam_idx")
                    st.toggle("Enable live webcam polling", value=True, key="nav_rt_webcam_poll")
                    st.caption("Live laptop camera feed updates automatically in the right-hand navigation HUD.")

                # Optional quick start-room anchor so AR floor chevrons + 3D pin appear immediately
                anc_col1, anc_col2 = st.columns([1.6, 1.0])
                anchor_choice = anc_col1.selectbox(
                    "Anchor start room (for instant AR chevrons & pin)",
                    [""] + loc_ids,
                    index=0,
                    format_func=lambda lid: "Auto (Visual / QR / SLAM)" if not lid else loc_labels[lid],
                    key="nav_rt_anchor_src",
                )
                if anc_col2.button("Show AR Route", key="nav_rt_anchor_btn", width="stretch"):
                    target_anchor = anchor_choice or st.session_state.get("current_location_id") or loc_ids[0]
                    anch_state = rt_ctrl.set_anchor_plan(target_anchor)
                    st.session_state["nav_session_state"] = "active"
                    st.session_state["current_location_id"] = target_anchor
                    st.session_state["user_pos_xy"] = anch_state.get("user_pos_xy")
                    st.session_state["user_heading_deg"] = anch_state.get("heading_deg") or 0.0
                    if anch_state.get("plan"):
                        st.session_state["active_route_plan"] = anch_state["plan"]
                        st.session_state["active_route_env_id"] = env_id
                    st.session_state["deviation_report"] = None
                    st.rerun()

                stride_est = (
                    estimate_walking_metrics(
                        1.0,
                        is_calibrated=True,
                        profile=str(walk_cfg.get("profile", "men")),
                        uk_shoe_size=float(walk_cfg.get("uk_shoe_size", 8.0)),
                    ).get("stride_length_m")
                    or 0.65
                )
                components.html(render_mobile_sensor_hud_html(stride_length_m=float(stride_est)), height=74)
                dr1, dr2 = st.columns(2)
                step_n = 1 if dr1.button("+1 Step Forward (Dead-Reckon)", key="nav_dr_step1", width="stretch") else 0
                if dr2.button("+3 Steps Forward", key="nav_dr_step3", width="stretch"):
                    step_n = 3
                if step_n > 0:
                    if rt_ctrl.dead_reckoning.pos_xy is None and st.session_state.get("user_pos_xy") is not None:
                        rt_ctrl.dead_reckoning.set_visual_anchor(
                            st.session_state["user_pos_xy"],
                            st.session_state.get("user_heading_deg") or 0.0,
                        )
                        if st.session_state.get("active_route_plan"):
                            rt_ctrl._active_plan = st.session_state["active_route_plan"]
                    dr_state = rt_ctrl.step_forward(steps=step_n, stride_length_m=float(stride_est))
                    if dr_state.get("user_pos_xy") is not None:
                        st.session_state["user_pos_xy"] = dr_state["user_pos_xy"]
                        if dr_state.get("location_id"):
                            st.session_state["current_location_id"] = dr_state["location_id"]
                        if dr_state.get("plan"):
                            st.session_state["active_route_plan"] = dr_state["plan"]
                            st.session_state["active_route_env_id"] = env_id
                        if dr_state.get("deviation") is not None:
                            st.session_state["deviation_report"] = dr_state["deviation"]
                    else:
                        st.warning(
                            "Walk anchor not initialized yet — localize once visually or select a manual start first."
                        )

        st.caption("Quick Nearest-Facility Route")
        qf1, qf2, qf3 = st.columns(3)
        quick_choice: tuple[str, tuple[str, ...]] | None = None
        if qf1.button("Exit", width="stretch"):
            quick_choice = ("Exit", ("entrance", "exit"))
        if qf2.button("Elevator", width="stretch"):
            quick_choice = ("Elevator", ("elevator", "lift"))
        if qf3.button("Restroom", width="stretch"):
            quick_choice = ("Restroom", ("restroom", "toilet", "washroom"))

        if quick_choice is not None:
            q_label, q_terms = quick_choice
            q_start = manual_source_id or st.session_state.get("current_location_id") or loc_ids[0]
            nearest_res = indoor_map.find_nearest_by_category(
                q_start,
                q_terms,
                algorithm=map_algo,
                accessible_only=accessible_only,
                avoid_stairs=avoid_stairs,
                avoid_edges=avoid_edges,
            )
            if nearest_res["found"]:
                q_dest = nearest_res["destination_id"]
                q_plan = nearest_res["plan"]
                q_plan["directions"] = build_turn_instructions(indoor_map, q_plan["route"])
                st.session_state["selected_destination_id"] = q_dest
                st.session_state["current_location_id"] = q_start
                st.session_state["active_route_plan"] = q_plan
                st.session_state["active_route_env_id"] = env_id
                st.session_state["deviation_report"] = None
                st.session_state["last_audio_event"] = "localized"
                st.rerun()
            else:
                st.warning(nearest_res["message"])

        btn_label = (
            "Reset Real-Time Navigation State"
            if loc_mode == "Live Camera Stream (Real-Time)"
            else (
                "Localize, Route & Check Obstacles"
                if loc_mode == "Visual Localization (Camera / Image)"
                else "Plan Route"
            )
        )
        if st.button(btn_label, type="primary", width="stretch"):
            if loc_mode == "Live Camera Stream (Real-Time)":
                rt_ctrl.live_localizer.pose_filter.reset()
                st.session_state.pop("active_route_plan", None)
                st.session_state.pop("deviation_report", None)
                st.session_state.pop("current_location_id", None)
                st.rerun()
            elif loc_mode == "Visual Localization (Camera / Image)":
                if frame_rgb is None:
                    st.error("Provide an image, camera photo, webcam snapshot, or video frame first.")
                else:
                    with st.spinner("Localizing camera & checking local obstacles…"):
                        if selected_slam_map is not None and len(selected_slam_map.point_cloud.xyz) > 0:
                            live_loc = st.session_state.get("live_localizer")
                            if live_loc is None:
                                try:
                                    ocr_be = get_ocr_backend("auto")
                                except Exception:
                                    ocr_be = None
                                live_loc = LiveCameraLocalizer(ocr_backend=ocr_be)
                                st.session_state["live_localizer"] = live_loc
                            saved_pats = active_env.get("ocr_patterns_json")
                            pats = json.loads(saved_pats) if saved_pats else None
                            pose_res = live_loc.localize_frame(
                                frame_rgb,
                                selected_slam_map,
                                indoor_map=indoor_map,
                                ocr_records=ocr_records,
                                ocr_patterns=pats,
                                floor=selected_slam_meta["floor"] if selected_slam_meta else None,
                            )
                            loc_res = {
                                "localized": pose_res["localized"],
                                "status": (
                                    "Localized (6-DoF PnP)" if pose_res["localized"] else "Unknown location (rejected)"
                                ),
                                "reason": pose_res["reason"],
                                "location_id": pose_res["nearest_node_id"],
                                "location_name": (
                                    indoor_map.locations[pose_res["nearest_node_id"]]["name"]
                                    if pose_res["nearest_node_id"] in indoor_map.locations
                                    else None
                                ),
                                "confidence": pose_res["confidence"],
                                "good_matches": pose_res["good_matches"],
                                "inliers": pose_res["inliers"],
                                "position_xyz": pose_res["position_xyz"],
                                "heading_deg": pose_res["heading_deg"],
                                "latency_ms": pose_res["latency_ms"],
                                "ocr_texts": pose_res["ocr_texts"],
                                "candidates": pose_res["candidates"],
                                "quality": None,
                            }
                        else:
                            qr_det = detect_qr_anchor(frame_rgb)
                            qr_node = None
                            if qr_det is not None:
                                norm_qr = qr_det.payload.strip().upper()
                                start_tok = norm_qr.split("->", 1)[0].strip() if "->" in norm_qr else norm_qr
                                for lid, loc_item in indoor_map.locations.items():
                                    lqr = str(loc_item.get("qr_code", "")).strip().upper()
                                    lname = str(loc_item.get("name", "")).strip().upper()
                                    if (lqr and lqr in {norm_qr, start_tok}) or lname in {norm_qr, start_tok}:
                                        qr_node = lid
                                        break
                            if qr_node is not None and qr_det is not None:
                                lobj = indoor_map.locations[qr_node]
                                loc_res = {
                                    "localized": True,
                                    "status": f"Localized via QR Anchor ({qr_det.stage})",
                                    "reason": f"Decoded QR '{qr_det.payload}' matched '{lobj['name']}'.",
                                    "location_id": qr_node,
                                    "location_name": lobj["name"],
                                    "confidence": 0.92,
                                    "good_matches": 0,
                                    "inliers": 0,
                                    "heading_deg": -(qr_det.bearing_deg or 0.0),
                                    "qr_payload": qr_det.payload,
                                    "candidates": [],
                                    "quality": None,
                                }
                            else:
                                localizer = _get_localizer()
                                references = build_reference_records(storage, env_id, localizer)
                                loc_res = localizer.localize(frame_rgb, references)

                        local_obs = analyze_local_frame(
                            frame_rgb,
                            goal_cell=(0, vision_settings["grid_cols"] // 2),
                            use_detection=vision_settings["use_detection"],
                            confidence=vision_settings["confidence"],
                            selected_classes=vision_settings["selected_classes"],
                            model_name=vision_settings["model_name"],
                            use_segmentation=vision_settings["use_segmentation"],
                            use_depth=vision_settings["use_depth"],
                            grid_rows=vision_settings["grid_rows"],
                            grid_cols=vision_settings["grid_cols"],
                            algorithm=vision_settings["local_algorithm"],
                            diagonal=vision_settings["diagonal"],
                        )

                    st.session_state["last_localization"] = loc_res
                    st.session_state["last_local_check"] = local_obs
                    st.session_state["last_query_frame"] = frame_rgb

                    if loc_res["localized"] and loc_res["location_id"]:
                        curr_id = loc_res["location_id"]
                        st.session_state["current_location_id"] = curr_id
                        st.session_state["user_pos_xy"] = (
                            (float(loc_res["position_xyz"][0]), float(loc_res["position_xyz"][1]))
                            if loc_res.get("position_xyz")
                            else (
                                (float(indoor_map.locations[curr_id]["x"]), float(indoor_map.locations[curr_id]["y"]))
                                if indoor_map.locations[curr_id].get("x") is not None
                                else None
                            )
                        )
                        st.session_state["user_heading_deg"] = loc_res.get("heading_deg")
                        active_plan = st.session_state.get("active_route_plan")
                        active_env_id = st.session_state.get("active_route_env_id")
                        if (
                            active_plan
                            and active_plan.get("found")
                            and active_env_id == env_id
                            and active_plan.get("route", [None])[-1] == dest_id
                        ):
                            dev = evaluate_live_navigation_progress(
                                indoor_map,
                                active_plan["route"],
                                dest_id,
                                loc_res.get("position_xyz"),
                                curr_id,
                                algorithm=map_algo,
                                accessible_only=accessible_only,
                                avoid_stairs=avoid_stairs,
                                avoid_edges=avoid_edges,
                            )
                            st.session_state["deviation_report"] = dev
                            if dev["plan"]:
                                st.session_state["active_route_plan"] = dev["plan"]
                            storage.record_history(
                                env_id,
                                event_type=(
                                    "reroute"
                                    if dev["deviated"]
                                    else ("arrival" if dev["status"] == "arrived" else "localization")
                                ),
                                source_id=curr_id,
                                destination_id=dest_id,
                                predicted_location_id=curr_id,
                                confidence=loc_res["confidence"],
                                status=dev["status"],
                                details=dev["message"],
                            )
                        else:
                            plan = indoor_map.plan_route(
                                curr_id,
                                dest_id,
                                algorithm=map_algo,
                                accessible_only=accessible_only,
                                avoid_stairs=avoid_stairs,
                                avoid_edges=avoid_edges,
                            )
                            if plan["found"]:
                                plan["directions"] = build_turn_instructions(indoor_map, plan["route"])
                            st.session_state["active_route_plan"] = plan
                            st.session_state["active_route_env_id"] = env_id
                            st.session_state["deviation_report"] = None
                            storage.record_history(
                                env_id,
                                event_type="route_planned",
                                source_id=curr_id,
                                destination_id=dest_id,
                                predicted_location_id=curr_id,
                                confidence=loc_res["confidence"],
                                status=plan["status"],
                                details=f"{loc_res['location_name']} -> {loc_labels[dest_id]}",
                            )
                    else:
                        storage.record_history(
                            env_id,
                            event_type="localization_unknown",
                            destination_id=dest_id,
                            confidence=loc_res["confidence"],
                            status=loc_res["status"],
                            details=loc_res["reason"],
                        )
            else:
                if manual_source_id is not None:
                    plan = indoor_map.plan_route(
                        manual_source_id,
                        dest_id,
                        algorithm=map_algo,
                        accessible_only=accessible_only,
                        avoid_stairs=avoid_stairs,
                        avoid_edges=avoid_edges,
                    )
                    if plan["found"]:
                        plan["directions"] = build_turn_instructions(indoor_map, plan["route"])
                    st.session_state["current_location_id"] = manual_source_id
                    loc_obj = indoor_map.locations.get(manual_source_id, {})
                    st.session_state["user_pos_xy"] = (
                        (float(loc_obj["x"]), float(loc_obj["y"]))
                        if loc_obj.get("x") is not None and loc_obj.get("y") is not None
                        else None
                    )
                    st.session_state["user_heading_deg"] = 0.0
                    st.session_state["active_route_plan"] = plan
                    st.session_state["active_route_env_id"] = env_id
                    st.session_state["deviation_report"] = None
                    if st.session_state["user_pos_xy"] is not None:
                        rt_ctrl.dead_reckoning.set_visual_anchor(st.session_state["user_pos_xy"], 0.0)
                        rt_ctrl._active_plan = plan
                    storage.record_history(
                        env_id,
                        event_type="route_planned_manual",
                        source_id=manual_source_id,
                        destination_id=dest_id,
                        status=plan["status"],
                        details=f"Manual start: {loc_labels[manual_source_id]} -> {loc_labels[dest_id]}",
                    )

        # Localization diagnostic card
        last_loc: dict[str, Any] | None = st.session_state.get("last_localization")
        if last_loc and loc_mode == "Visual Localization (Camera / Image)":
            st.markdown("#### Localization Result")
            if last_loc["localized"]:
                st.success(
                    f"**Identified Location:** {last_loc['location_name']} "
                    f"(Confidence: **{last_loc['confidence']:.1%}**, "
                    f"Matches: **{last_loc['good_matches']}**, Inliers: **{last_loc['inliers']}**)"
                )
                q_frame = st.session_state.get("last_query_frame")
                act_plan = st.session_state.get("active_route_plan")
                if (
                    q_frame is not None
                    and act_plan
                    and act_plan.get("found")
                    and st.session_state.get("active_route_env_id") == env_id
                ):
                    dirs = act_plan.get("directions") or []
                    nxt = dirs[1] if len(dirs) > 1 else (dirs[0] if dirs else "")
                    dev_curr = st.session_state.get("deviation_report")
                    upos = st.session_state.get("user_pos_xy")
                    uhdg = st.session_state.get("user_heading_deg")
                    hud_state = {
                        "localized": True,
                        "location_name": last_loc["location_name"],
                        "confidence": last_loc["confidence"],
                        "route_status": dev_curr["status"] if dev_curr else "planned",
                        "next_instruction": (dev_curr.get("next_instruction") if dev_curr else None) or nxt,
                        "remaining_label": (
                            dev_curr.get("remaining_label")
                            if dev_curr
                            else format_distance(act_plan["total_distance"], indoor_map.is_scale_calibrated)
                        ),
                        "heading_error_deg": compute_heading_error_deg(indoor_map, act_plan["route"], upos, uhdg),
                        "plan": act_plan,
                        "user_pos_xy": upos,
                        "heading_deg": uhdg,
                        "safety": (st.session_state.get("last_local_check") or {}).get("safety", {}),
                    }
                    ar_img = draw_realtime_nav_hud(q_frame, hud_state, indoor_map=indoor_map)
                    st.image(ar_img, caption="AR Route Direction Overlay (Blue Floor Guide + Minimap)", width="stretch")
            else:
                st.error(f"**{last_loc['status']}** — {last_loc['reason']}")
                st.info("Fallback: switch **Start position method** above to **Manual Starting Location**.")

            if last_loc.get("quality"):
                q = last_loc["quality"]
                qm1, qm2, qm3, qm4 = st.columns(4)
                qm1.metric("Quality", f"{q['quality_score']:.0%}")
                qm2.metric("Sharpness", f"{q['blur_score']:.0f}")
                qm3.metric("Brightness", f"{q['brightness']:.0f}")
                qm4.metric("Keypoints", q["query_keypoints"])
            elif last_loc.get("latency_ms") is not None:
                lm1, lm2, lm3 = st.columns(3)
                lm1.metric("Latency", f"{last_loc['latency_ms']:.1f} ms")
                lm2.metric("PnP Inliers", last_loc["inliers"])
                lm3.metric("OCR Cue", ", ".join(last_loc.get("ocr_texts") or []) or "—")

            if last_loc.get("candidates"):
                with st.expander("Top Candidate Locations", expanded=not last_loc["localized"]):
                    cand_df = pd.DataFrame(last_loc["candidates"])
                    if "confidence" in cand_df.columns:
                        cand_df["confidence"] = cand_df["confidence"].map(lambda v: f"{v:.1%}")
                    st.dataframe(cand_df, hide_index=True, width="stretch")

            if last_loc.get("best_file_path") and st.session_state.get("last_query_frame") is not None:
                ref_rgb = storage.load_image_rgb(last_loc["best_file_path"])
                if ref_rgb is not None:
                    with st.expander("Visual Feature Match Preview"):
                        match_vis = visualization.draw_localization_matches(
                            st.session_state["last_query_frame"],
                            ref_rgb,
                            last_loc.get("query_keypoints_xy"),
                            last_loc.get("best_ref_keypoints_xy"),
                            last_loc.get("best_matched_pairs", []),
                        )
                        st.image(
                            match_vis,
                            caption=f"Top ORB matches vs {last_loc.get('best_angle_label', 'Reference')}",
                            width="stretch",
                        )

    with col_right:
        st.markdown("#### 3. 2D & 3D Route Map + Step-by-Step Directions")
        floor_sel = st.selectbox("Floor filter", floors_available, key="nav_floor_filter")
        is_rt_video = loc_mode == "Visual Localization (Camera / Image)" and bool(
            st.session_state.get("nav_realtime_video_play")
        )
        is_rt_stream = loc_mode == "Live Camera Stream (Real-Time)"

        def _render_navigation_outputs(
            dev_rep: dict[str, Any] | None,
            active_nav_plan: dict[str, Any] | None,
            curr_loc_id: str | None,
            user_pos_xy: tuple[float, float] | None,
            user_heading: float | None,
            last_obs: dict[str, Any] | None,
            audio_override: str | None = None,
            allow_3d_tab: bool = True,
        ) -> None:
            if dev_rep:
                if dev_rep["status"] == "arrived":
                    st.success(f"🎉 {dev_rep['message']}")
                elif dev_rep["deviated"]:
                    st.warning(f"🔄 {dev_rep['message']} · Remaining: {dev_rep.get('remaining_label', '')}")
                elif dev_rep["status"] == "on_route":
                    st.info(f"🧭 {dev_rep['message']} · Next: {dev_rep.get('next_instruction', '')}")

            traj_xy = (
                [[float(kf.position_xyz[0]), float(kf.position_xyz[1])] for kf in selected_slam_map.keyframes]
                if selected_slam_map is not None
                else []
            )
            occ_grid = selected_slam_map.occupancy_grid if selected_slam_map is not None else None

            if active_nav_plan and active_nav_plan["found"]:
                dirs_for_cue = active_nav_plan.get("directions") or build_turn_instructions(
                    indoor_map, active_nav_plan["route"]
                )
                lead_step = (
                    str(dev_rep.get("next_instruction"))
                    if (dev_rep and dev_rep.get("next_instruction"))
                    else (dirs_for_cue[1] if len(dirs_for_cue) > 1 else dirs_for_cue[0])
                )
                cue_short = format_simple_cue(lead_step, dev_rep["status"] if dev_rep else "on_route")
                st.markdown(
                    f"""
                    <div class="cue-banner">
                        <div style="font-size:0.74rem;color:#1D4ED8;letter-spacing:0.04em;">NEXT NAVIGATION CUE</div>
                        <div style="font-size:1.18rem;color:#0F294A;margin:2px 0;">{cue_short}</div>
                        <div style="font-size:0.88rem;color:#334155;font-weight:500;">{lead_step}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                walk_cfg_local = st.session_state.get("walk_settings", {})
                walk_stats = estimate_walking_metrics(
                    active_nav_plan["total_distance"],
                    is_calibrated=indoor_map.is_scale_calibrated,
                    walking_speed_mps=float(walk_cfg_local.get("speed_mps", 0.80)),
                    profile=str(walk_cfg_local.get("profile", "men")),
                    uk_shoe_size=float(walk_cfg_local.get("uk_shoe_size", 8.0)),
                )
                m1, m2 = st.columns(2)
                m1.metric(
                    "Total Distance", format_distance(active_nav_plan["total_distance"], indoor_map.is_scale_calibrated)
                )
                m2.metric("Walking ETA", walk_stats["eta_text"])
                m3, m4 = st.columns(2)
                m3.metric("Est. Steps", walk_stats["steps_text"])
                m4.metric(
                    "Stops / Alts",
                    f"{len(active_nav_plan['route'])} / {len(active_nav_plan.get('alternatives', []))}",
                )
            elif active_nav_plan and not active_nav_plan["found"]:
                st.error(active_nav_plan["message"])

            tab_names = (
                ["2D Interactive Map", "3D Game-Style Map", "Static Graph"] if allow_3d_tab else ["2D Interactive Map"]
            )
            map_tabs = st.tabs(tab_names)
            primary_route = active_nav_plan["route"] if (active_nav_plan and active_nav_plan["found"]) else []
            alt_routes = (
                [alt["route"] for alt in active_nav_plan.get("alternatives", [])]
                if (active_nav_plan and active_nav_plan["found"])
                else []
            )

            with map_tabs[0]:
                html_2d = render_2d_map_html(
                    indoor_map,
                    occupancy_grid=occ_grid,
                    trajectory_xy=traj_xy,
                    primary_route=primary_route,
                    alternative_routes=alt_routes,
                    user_pos_xy=user_pos_xy,
                    user_heading_deg=user_heading,
                    floor_filter=floor_sel,
                    height_px=480,
                )
                components.html(html_2d, height=495)

            if allow_3d_tab:
                with map_tabs[1]:
                    html_3d = render_3d_map_html(
                        indoor_map,
                        map_result=selected_slam_map,
                        primary_route=primary_route,
                        user_pos_xy=user_pos_xy,
                        user_heading_deg=user_heading,
                        floor_filter=floor_sel,
                        height_px=540,
                    )
                    components.html(html_3d, height=555)

                with map_tabs[2]:
                    fig = visualization.indoor_map_figure(
                        indoor_map,
                        primary_route=primary_route or None,
                        alternative_routes=alt_routes or None,
                        current_location_id=curr_loc_id,
                        destination_id=dest_id,
                    )
                    st.pyplot(fig)
                    plt.close(fig)

            if active_nav_plan and active_nav_plan["found"]:
                au1, au2, au3 = st.columns(3)
                en_tts = au1.toggle("Voice TTS", value=False, key="nav_en_tts")
                en_earcon = au2.toggle("Audio Earcons", value=True, key="nav_en_earcon")
                en_compass = au3.toggle("Sonic Compass", value=False, key="nav_en_compass")
                dirs_list = active_nav_plan.get("directions") or build_turn_instructions(indoor_map, primary_route)
                next_step_txt = dirs_list[1] if len(dirs_list) > 1 else dirs_list[0]
                audio_event = audio_override or "idle"
                if audio_event == "idle" and dev_rep:
                    if dev_rep["status"] == "arrived":
                        audio_event = "arrived"
                    elif dev_rep["deviated"]:
                        audio_event = "rerouted"
                    elif dev_rep["status"] == "on_route":
                        audio_event = "turn"
                elif audio_event == "idle" and st.session_state.pop("last_audio_event", None):
                    audio_event = "localized"
                head_err = compute_heading_error_deg(indoor_map, primary_route, user_pos_xy, user_heading)
                components.html(
                    render_audio_guidance_html(
                        instruction_text=next_step_txt,
                        event_kind=audio_event,
                        heading_error_deg=head_err,
                        enable_tts=en_tts,
                        enable_earcons=en_earcon,
                        enable_sonic_compass=en_compass,
                    ),
                    height=52,
                )

                st.markdown("**Step-by-Step Building Directions**")
                for idx, step in enumerate(dirs_list, start=1):
                    st.write(f"**{idx}.** {step}")

                if active_nav_plan.get("alternatives"):
                    with st.expander(f"Alternative Routes ({len(active_nav_plan['alternatives'])})"):
                        for idx, alt in enumerate(active_nav_plan["alternatives"], start=1):
                            st.markdown(
                                f"**Alternative {idx}** — Total distance: "
                                f"**{format_distance(alt['total_distance'], indoor_map.is_scale_calibrated)}**"
                            )
                            st.write(" → ".join(alt["route_names"]))
                            for s_idx, step in enumerate(alt["directions"], start=1):
                                st.caption(f"{s_idx}. {step}")
            elif not active_nav_plan:
                st.info("Localize from an image/camera or choose a manual starting location and click **Plan Route**.")

            if last_obs is not None:
                st.divider()
                st.markdown("#### 4. Local Camera View — Obstacle & Free-Space Safety (Warning Only)")
                safety = last_obs["safety"]
                if safety["severity"] == "danger":
                    st.error(f"⛔ **Obstacle Warning:** {safety['alert']}")
                elif safety["severity"] == "warning":
                    st.warning(f"⚠️ **Caution:** {safety['alert']}")
                else:
                    st.success(f"✅ **Local Forward View Clear:** {safety['alert']}")
                with st.expander("Inspect Local Frame Detections, Free Space & Grid Path"):
                    _render_local_analysis_tabs(last_obs)

        is_nav_paused = st.session_state.get("nav_session_state") == "paused"
        active_cam_backend = str(st.session_state.get("nav_rt_cam_backend") or "Instant Browser AR Camera (HTML5)")
        if is_rt_video or (is_rt_stream and active_cam_backend != "Instant Browser AR Camera (HTML5)"):

            @st.fragment(run_every=0.75)
            def _realtime_nav_fragment() -> None:
                assert rt_ctrl is not None
                live_rgb = None
                if is_nav_paused:
                    paused_reader = st.session_state.get("persistent_webcam_reader")
                    if paused_reader is not None:
                        paused_reader.release()
                    st.info("Navigation is **Paused**. Click **Resume** to continue live tracking.")
                elif is_rt_video and rt_video_samples:
                    idx = int(st.session_state.get("nav_rt_vid_idx", 0)) % len(rt_video_samples)
                    sec, bgr = rt_video_samples[idx]
                    live_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    rt_ctrl.process_frame(
                        live_rgb,
                        force=True,
                        run_obstacles=True,
                        run_doors=True,
                        use_detection=vision_settings["use_detection"],
                        confidence=vision_settings["confidence"],
                    )
                    st.session_state["nav_rt_vid_idx"] = (idx + 1) % len(rt_video_samples)
                    st.caption(
                        f"Live Auto-Walk Playback · Video t={sec:.1f}s (frame {idx + 1}/{len(rt_video_samples)})"
                    )
                elif (
                    is_rt_stream
                    and st.session_state.get("nav_rt_cam_backend") == "Local OpenCV Webcam Polling"
                    and st.session_state.get("nav_rt_webcam_poll", True)
                ):
                    try:
                        cam_idx = int(st.session_state.get("nav_rt_cam_idx", 0))
                        reader = st.session_state.get("persistent_webcam_reader")
                        if reader is None:
                            reader = camera.PersistentWebcamReader(cam_idx)
                            st.session_state["persistent_webcam_reader"] = reader
                        live_rgb = reader.read_rgb(cam_idx)
                        rt_ctrl.process_frame(
                            live_rgb,
                            force=True,
                            run_obstacles=True,
                            run_doors=True,
                            use_detection=vision_settings["use_detection"],
                            confidence=vision_settings["confidence"],
                        )
                    except RuntimeError as exc:
                        st.error(str(exc))

                snap = rt_ctrl.get_snapshot()
                if live_rgb is not None:
                    hud = rt_ctrl.render_hud_frame(live_rgb)
                    st.image(
                        hud,
                        caption=f"Real-Time HUD · {snap['fps']:.1f} FPS · Doors: {snap['doors_detected']}",
                        width="stretch",
                    )
                else:
                    upos = snap.get("user_pos_xy") or st.session_state.get("user_pos_xy")
                    pos_txt = f"({upos[0]:.1f}, {upos[1]:.1f})" if upos else "—"
                    st.caption(
                        f"Live telemetry · Frames: **{snap['frames_processed']}** · Pose: **{pos_txt}** · "
                        f"Status: **{snap['status']}**"
                    )

                if snap["localized"] and snap["location_id"]:
                    st.session_state["current_location_id"] = snap["location_id"]
                    st.session_state["user_pos_xy"] = snap["user_pos_xy"]
                    st.session_state["user_heading_deg"] = snap["heading_deg"]
                    if snap.get("plan"):
                        st.session_state["active_route_plan"] = snap["plan"]
                        st.session_state["active_route_env_id"] = env_id
                    if snap.get("deviation") is not None:
                        st.session_state["deviation_report"] = snap["deviation"]
                elif snap["frames_processed"] > 0:
                    st.warning(f"Real-time localizer: {snap['status']} — {snap['reason']}")

                _render_navigation_outputs(
                    dev_rep=snap.get("deviation") or st.session_state.get("deviation_report"),
                    active_nav_plan=snap.get("plan")
                    or (
                        st.session_state.get("active_route_plan")
                        if st.session_state.get("active_route_env_id") == env_id
                        else None
                    ),
                    curr_loc_id=snap.get("location_id") or st.session_state.get("current_location_id"),
                    user_pos_xy=snap.get("user_pos_xy") or st.session_state.get("user_pos_xy"),
                    user_heading=(
                        snap.get("heading_deg")
                        if snap.get("heading_deg") is not None
                        else st.session_state.get("user_heading_deg")
                    ),
                    last_obs=snap.get("local_analysis") or st.session_state.get("last_local_check"),
                    audio_override=str(snap.get("audio_event") or "idle"),
                    allow_3d_tab=True,
                )

            _realtime_nav_fragment()
        else:
            snap_static = rt_ctrl.get_snapshot() if is_rt_stream else {}
            dev_rep_static: dict[str, Any] | None = snap_static.get("deviation") or st.session_state.get(
                "deviation_report"
            )
            active_plan_static: dict[str, Any] | None = snap_static.get("plan") or (
                st.session_state.get("active_route_plan")
                if st.session_state.get("active_route_env_id") == env_id
                else None
            )
            _render_navigation_outputs(
                dev_rep=dev_rep_static,
                active_nav_plan=active_plan_static,
                curr_loc_id=snap_static.get("location_id") or st.session_state.get("current_location_id"),
                user_pos_xy=snap_static.get("user_pos_xy") or st.session_state.get("user_pos_xy"),
                user_heading=(
                    snap_static.get("heading_deg")
                    if snap_static.get("heading_deg") is not None
                    else st.session_state.get("user_heading_deg")
                ),
                last_obs=snap_static.get("local_analysis") or st.session_state.get("last_local_check"),
                audio_override=str(snap_static.get("audio_event") or "idle") if is_rt_stream else None,
                allow_3d_tab=True,
            )


def render_obstacle_avoidance(vision_settings: dict[str, Any]) -> None:
    st.subheader("Local Camera & Obstacle Avoidance Lab")
    st.caption(
        "Analyzes a single camera, video, or webcam frame in image-grid coordinates (separate from building-wide map routing)."
    )
    frame_rgb, frame_label = _capture_frame_input(
        "local_lab",
        allow_webrtc=True,
        webrtc_settings=vision_settings,
    )
    if frame_rgb is not None:
        st.image(frame_rgb, caption=frame_label, width="stretch")
        st.markdown("#### Local Grid Navigation Target")
        col1, col2 = st.columns(2)
        grid_rows = vision_settings["grid_rows"]
        grid_cols = vision_settings["grid_cols"]
        dest_row = col1.slider("Target row (0 is far edge)", 0, grid_rows - 1, 0)
        dest_col = col2.slider("Target column", 0, grid_cols - 1, grid_cols // 2)

        if st.button("Analyze Selected Frame", type="primary"):
            with st.spinner("Running available vision models and local grid pathfinding…"):
                try:
                    result = analyze_local_frame(
                        frame_rgb,
                        goal_cell=(dest_row, dest_col),
                        use_detection=vision_settings["use_detection"],
                        confidence=vision_settings["confidence"],
                        selected_classes=vision_settings["selected_classes"],
                        model_name=vision_settings["model_name"],
                        use_segmentation=vision_settings["use_segmentation"],
                        use_depth=vision_settings["use_depth"],
                        grid_rows=grid_rows,
                        grid_cols=grid_cols,
                        algorithm=vision_settings["local_algorithm"],
                        diagonal=vision_settings["diagonal"],
                    )
                    st.session_state["analysis_result"] = result
                    st.success(f"Frame analyzed in {result['elapsed']:.2f}s ({result['fps']:.1f} FPS).")
                except Exception as exc:
                    st.error(f"Frame analysis failed: {exc}")

        analysis_res: dict[str, Any] | None = st.session_state.get("analysis_result")
        current_key = hashlib.sha1(frame_rgb.tobytes()).hexdigest()
        if analysis_res and analysis_res.get("frame_key") == current_key:
            _render_local_analysis_tabs(analysis_res)
        elif analysis_res:
            st.info("The selected frame changed. Click **Analyze Selected Frame** to refresh detections and replan.")


def render_map_manager(
    storage: StorageManager,
    active_env: dict[str, Any] | None,
    actor_role: str = "admin",
    default_tab: int = 0,
) -> None:
    st.subheader("Interactive Map Editor & Map Management")
    if actor_role != "admin":
        st.error("Admin role required to create, modify, or delete maps.")
        return

    if default_tab == 2:
        tab_titles = [
            "Connections & Interactive Editor",
            "Locations & Reference Images",
            "Saved Maps, Publish & Backups",
        ]
    else:
        tab_titles = [
            "Saved Maps, Publish & Backups",
            "Locations & Reference Images",
            "Connections & Interactive Editor",
        ]
    tabs_raw = st.tabs(tab_titles)
    tab_saved = tabs_raw[2] if default_tab == 2 else tabs_raw[0]
    tab_locs = tabs_raw[1]
    tab_editor = tabs_raw[0] if default_tab == 2 else tabs_raw[2]

    # --- Tab: Saved Maps & Publish ---
    with tab_saved:
        c_create, c_manage = st.columns(2, gap="large")
        with c_create:
            st.markdown("#### Register New Indoor Environment")
            with st.form("create_env_form", clear_on_submit=True):
                env_name = st.text_input("Environment Name", placeholder="e.g. City General Hospital / Terminal 2")
                env_type = st.selectbox("Building Type", list(BUILDING_TYPES))
                env_desc = st.text_area(
                    "Description (optional)", placeholder="Floors, wings, or notes about this building."
                )
                if st.form_submit_button("Create Environment", type="primary"):
                    try:
                        created = storage.create_environment(env_name, env_type, env_desc, actor_role=actor_role)
                        st.session_state["selected_env_id"] = created["environment_id"]
                        st.success(f"Created environment **{created['name']}**.")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

        with c_manage:
            st.markdown("#### Edit or Delete Active Environment")
            if active_env is None:
                st.info("Select or create an environment to edit.")
            else:
                with st.form("edit_env_form"):
                    new_name = st.text_input("Name", value=active_env["name"])
                    idx = (
                        list(BUILDING_TYPES).index(active_env["building_type"])
                        if active_env["building_type"] in BUILDING_TYPES
                        else len(BUILDING_TYPES) - 1
                    )
                    new_type = st.selectbox("Building Type", list(BUILDING_TYPES), index=idx)
                    new_desc = st.text_area("Description", value=active_env["description"])
                    pub_chk = st.checkbox("Published for User Navigation", value=bool(active_env.get("is_published")))
                    if st.form_submit_button("Save & Update Map Info", type="primary"):
                        try:
                            storage.update_environment(
                                active_env["environment_id"],
                                new_name,
                                new_type,
                                new_desc,
                                is_published=pub_chk,
                                actor_role=actor_role,
                            )
                            st.success("Map information saved.")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

                with st.expander("Danger Zone: Delete Map"):
                    st.warning(
                        "Deleting this map permanently removes its locations, reference images, SLAM artifacts, and history."
                    )
                    del_confirm = st.checkbox(
                        f"Confirm permanent deletion of '{active_env['name']}'",
                        key=f"del_confirm_{active_env['environment_id']}",
                    )
                    if st.button("Confirm Delete Map", type="secondary", disabled=not del_confirm):
                        storage.delete_environment(active_env["environment_id"], actor_role=actor_role)
                        st.session_state.pop("selected_env_id", None)
                        st.success("Map deleted permanently.")
                        st.rerun()

        st.divider()
        e_col, i_col = st.columns(2, gap="large")
        with e_col:
            st.markdown("#### Export Map (JSON & Full Zip Backup)")
            if active_env is not None:
                json_data = storage.export_environment_json(active_env["environment_id"])
                st.download_button(
                    "Download Environment Map JSON",
                    data=json_data,
                    file_name=f"{active_env['environment_id']}_map.json",
                    mime="application/json",
                )
                zip_bytes = storage.create_backup_zip(active_env["environment_id"])
                st.download_button(
                    "Download Full Map + SLAM Backup (.zip)",
                    data=zip_bytes,
                    file_name=f"{active_env['environment_id']}_backup.zip",
                    mime="application/zip",
                )
            else:
                st.caption("Select an environment to export.")
        with i_col:
            st.markdown("#### Import Map (JSON or Full Zip Backup)")
            uploaded_json = st.file_uploader(
                "Upload exported map JSON or .zip backup", type=["json", "zip"], key="import_map_json"
            )
            override_name = st.text_input("Imported environment name (optional)", key="import_env_name")
            if uploaded_json is not None and st.button("Import Map"):
                try:
                    raw = uploaded_json.getvalue()
                    if uploaded_json.name.lower().endswith(".zip"):
                        imported = storage.import_backup_zip(
                            raw, new_name=override_name.strip() or None, actor_role=actor_role
                        )
                    else:
                        imported = storage.import_environment_json(
                            raw.decode("utf-8"),
                            new_name=override_name.strip() or None,
                            actor_role=actor_role,
                        )
                    st.session_state["selected_env_id"] = imported["environment_id"]
                    st.success(f"Imported environment **{imported['name']}**.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Import failed: {exc}")

    # --- Tab 2: Locations & Reference Images ---
    with tab_locs:
        if active_env is None:
            st.info("Create or select an environment first.")
        else:
            env_id = active_env["environment_id"]
            l_left, l_right = st.columns([1, 1.3], gap="large")

            with l_left:
                st.markdown("#### Add New Location")
                with st.form("add_location_form", clear_on_submit=True):
                    loc_name = st.text_input("Location Name", placeholder="e.g. Main Lobby / Gate B4 / Ward 3")
                    f1, f2 = st.columns(2)
                    loc_floor = f1.text_input("Floor / Level", value="Ground")
                    loc_cat = f2.selectbox("Category", list(LOCATION_CATEGORIES))
                    c1, c2 = st.columns(2)
                    use_coords = st.checkbox("Specify 2D map coordinates (optional)", value=False)
                    coord_x = c1.number_input("X coordinate", value=0.0, step=1.0)
                    coord_y = c2.number_input("Y coordinate", value=0.0, step=1.0)
                    loc_desc = st.text_input("Description (optional)", placeholder="Landmarks, signage, etc.")
                    loc_qr = st.text_input("QR Anchor Payload (optional)", placeholder="e.g. ROOM-204 or LOC_01")
                    if st.form_submit_button("Register Location", type="primary"):
                        try:
                            storage.add_location(
                                environment_id=env_id,
                                name=loc_name,
                                floor=loc_floor,
                                category=loc_cat,
                                description=loc_desc,
                                x=coord_x if use_coords else None,
                                y=coord_y if use_coords else None,
                                qr_code=loc_qr,
                                actor_role=actor_role,
                            )
                            st.success(f"Registered location **{loc_name}**.")
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))

                locations = storage.list_locations(env_id)
                if locations:
                    st.markdown("#### Registered Locations")
                    loc_rows = [
                        {
                            "Name": loc["name"],
                            "Floor": loc["floor"],
                            "Category": loc["category"],
                            "Images": len(storage.list_reference_images(location_id=loc["location_id"])),
                        }
                        for loc in locations
                    ]
                    st.dataframe(pd.DataFrame(loc_rows), hide_index=True, width="stretch")

            with l_right:
                locations = storage.list_locations(env_id)
                if not locations:
                    st.info("Register a location on the left to manage its reference images.")
                else:
                    loc_map = {loc["location_id"]: loc for loc in locations}
                    selected_loc_id = st.selectbox(
                        "Manage Location & Reference Images",
                        list(loc_map.keys()),
                        format_func=lambda lid: f"{loc_map[lid]['name']} (Floor: {loc_map[lid]['floor']})",
                        key="manage_loc_select",
                    )
                    selected_loc = loc_map[selected_loc_id]

                    with st.expander("Edit / Delete Selected Location"):
                        with st.form("edit_loc_form"):
                            ed_name = st.text_input("Name", value=selected_loc["name"])
                            ed_floor = st.text_input("Floor", value=selected_loc["floor"])
                            cat_idx = (
                                list(LOCATION_CATEGORIES).index(selected_loc["category"])
                                if selected_loc["category"] in LOCATION_CATEGORIES
                                else len(LOCATION_CATEGORIES) - 1
                            )
                            ed_cat = st.selectbox("Category", list(LOCATION_CATEGORIES), index=cat_idx)
                            ed_desc = st.text_input("Description", value=selected_loc["description"])
                            ed_qr = st.text_input("QR Anchor Payload (optional)", value=selected_loc.get("qr_code", ""))
                            ec1, ec2 = st.columns(2)
                            ed_x = ec1.number_input(
                                "X", value=float(selected_loc["x"]) if selected_loc["x"] is not None else 0.0
                            )
                            ed_y = ec2.number_input(
                                "Y", value=float(selected_loc["y"]) if selected_loc["y"] is not None else 0.0
                            )
                            keep_coords = st.checkbox("Store X/Y coordinates", value=selected_loc["x"] is not None)
                            if st.form_submit_button("Update Location"):
                                try:
                                    storage.update_location(
                                        selected_loc_id,
                                        name=ed_name,
                                        floor=ed_floor,
                                        category=ed_cat,
                                        description=ed_desc,
                                        x=ed_x if keep_coords else None,
                                        y=ed_y if keep_coords else None,
                                        clear_coords=not keep_coords,
                                        qr_code=ed_qr,
                                        actor_role=actor_role,
                                    )
                                    st.success("Location updated.")
                                    st.rerun()
                                except ValueError as exc:
                                    st.error(str(exc))
                        if st.button("Delete This Location", key="del_loc_btn"):
                            storage.delete_location(selected_loc_id, actor_role=actor_role)
                            st.success("Location deleted.")
                            st.rerun()

                        if len(locations) >= 2:
                            st.divider()
                            merge_target = st.selectbox(
                                "Merge this location into another (combine duplicate nodes)",
                                [lid for lid in loc_map if lid != selected_loc_id],
                                format_func=lambda lid: loc_map[lid]["name"],
                                key="merge_target_sel",
                            )
                            if st.button("Merge Into Selected Target"):
                                storage.merge_locations(env_id, selected_loc_id, merge_target, actor_role=actor_role)
                                st.success("Merged duplicate nodes.")
                                st.rerun()

                        if not selected_loc.get("confirmed", 1):
                            if st.button("Confirm Auto-Generated Node", key="confirm_loc_btn", type="primary"):
                                storage.update_location(selected_loc_id, confirmed=True, actor_role=actor_role)
                                st.success("Node confirmed.")
                                st.rerun()

                    st.markdown(f"#### Reference Images for **{selected_loc['name']}**")
                    st.caption(
                        "Upload multiple angles (e.g., Front, Left, Corridor View) for reliable ORB localization."
                    )
                    angle_label = st.text_input("Viewing angle / label", value="Front View", key="ref_angle_label")
                    ref_source = st.radio(
                        "Add reference via",
                        ["Upload Image(s)", "Take Photo", "Webcam Snapshot"],
                        horizontal=True,
                        key="ref_img_source",
                    )

                    localizer = _get_localizer()
                    if ref_source == "Upload Image(s)":
                        ref_files = st.file_uploader(
                            "Select one or more reference images",
                            type=["jpg", "jpeg", "png", "bmp", "webp"],
                            accept_multiple_files=True,
                            key="ref_multi_upload",
                        )
                        if ref_files and st.button("Save Uploaded Reference Images", type="primary"):
                            saved = 0
                            for f in ref_files:
                                try:
                                    raw_bytes = f.getvalue()
                                    validate_image_upload(f.name, raw_bytes, max_mb=CONFIG.max_image_upload_mb)
                                    rgb = camera.image_from_bytes(raw_bytes)
                                    bundle = localizer.extract_features(rgb)
                                    storage.add_reference_image(
                                        location_id=selected_loc_id,
                                        image_rgb=rgb,
                                        angle_label=angle_label,
                                        quality_score=bundle.quality.quality_score,
                                        keypoint_count=bundle.keypoint_count,
                                        descriptors=bundle.descriptors,
                                        keypoints_xy=bundle.keypoints_xy,
                                    )
                                    saved += 1
                                    if bundle.quality.warnings:
                                        st.warning(f"{f.name}: " + " ".join(bundle.quality.warnings))
                                except Exception as exc:
                                    st.error(f"{f.name}: {exc}")
                            if saved:
                                st.success(f"Saved {saved} reference image(s).")
                                st.rerun()

                    elif ref_source == "Take Photo":
                        ref_photo = st.camera_input("Capture reference photo", key="ref_cam_photo")
                        if ref_photo is not None and st.button("Save Captured Photo", type="primary"):
                            try:
                                rgb = camera.image_from_bytes(ref_photo.getvalue())
                                bundle = localizer.extract_features(rgb)
                                storage.add_reference_image(
                                    location_id=selected_loc_id,
                                    image_rgb=rgb,
                                    angle_label=angle_label,
                                    quality_score=bundle.quality.quality_score,
                                    keypoint_count=bundle.keypoint_count,
                                    descriptors=bundle.descriptors,
                                    keypoints_xy=bundle.keypoints_xy,
                                )
                                st.success(f"Saved reference photo ({bundle.keypoint_count} ORB keypoints).")
                                st.rerun()
                            except Exception as exc:
                                st.error(str(exc))

                    else:
                        wc_idx = st.selectbox("Webcam index", range(4), key="ref_wc_idx")
                        if st.button("Capture & Save Webcam Reference", type="primary"):
                            try:
                                rgb = camera.capture_webcam(int(wc_idx))
                                bundle = localizer.extract_features(rgb)
                                storage.add_reference_image(
                                    location_id=selected_loc_id,
                                    image_rgb=rgb,
                                    angle_label=angle_label,
                                    quality_score=bundle.quality.quality_score,
                                    keypoint_count=bundle.keypoint_count,
                                    descriptors=bundle.descriptors,
                                    keypoints_xy=bundle.keypoints_xy,
                                )
                                st.success(f"Saved webcam reference ({bundle.keypoint_count} ORB keypoints).")
                                st.rerun()
                            except Exception as exc:
                                st.error(str(exc))

                    existing_refs = storage.list_reference_images(location_id=selected_loc_id)
                    if existing_refs:
                        st.markdown(f"**Stored Reference Images ({len(existing_refs)})**")
                        cols = st.columns(3)
                        for i, ref in enumerate(existing_refs):
                            with cols[i % 3]:
                                ref_img = storage.load_image_rgb(ref["file_path"])
                                if ref_img is not None:
                                    st.image(ref_img, width="stretch")
                                else:
                                    st.warning("Image file missing on disk.")
                                st.caption(
                                    f"**{ref['angle_label']}** · {ref['width']}×{ref['height']}\n"
                                    f"Keypoints: {ref['keypoint_count']} · Quality: {ref['quality_score']:.0%}"
                                )
                                if st.button("Delete", key=f"del_ref_{ref['image_id']}"):
                                    storage.delete_reference_image(ref["image_id"])
                                    st.rerun()
                    else:
                        st.info("No reference images registered for this location yet.")

    # --- Tab 3: Connections & Map Preview ---
    with tab_editor:
        if active_env is None:
            st.info("Create or select an environment first.")
        else:
            env_id = active_env["environment_id"]
            locations = storage.list_locations(env_id)
            if len(locations) < 2:
                st.info("Register at least 2 locations before creating map connections.")
            else:
                loc_labels = {loc["location_id"]: f"{loc['name']} ({loc['floor']})" for loc in locations}
                loc_ids = list(loc_labels.keys())

                c_form, c_map = st.columns([1, 1.3], gap="large")
                with c_form:
                    st.markdown("#### Connect Two Locations")
                    with st.form("add_conn_form"):
                        src_id = st.selectbox("From", loc_ids, format_func=lambda x: loc_labels[x], key="conn_src")
                        dst_id = st.selectbox(
                            "To",
                            loc_ids,
                            index=min(1, len(loc_ids) - 1),
                            format_func=lambda x: loc_labels[x],
                            key="conn_dst",
                        )
                        d1, d2 = st.columns(2)
                        distance = d1.number_input("Distance / Cost", min_value=0.1, value=10.0, step=1.0)
                        conn_type = d2.selectbox("Connection Type", list(CONNECTION_TYPES))
                        b1, b2 = st.columns(2)
                        bidir = b1.checkbox("Bidirectional", value=True)
                        accessible = b2.checkbox("Wheelchair Accessible", value=(conn_type != "stairs"))
                        notes = st.text_input("Notes (optional)", placeholder="e.g. Past main reception")
                        if st.form_submit_button("Save Connection", type="primary"):
                            try:
                                storage.add_connection(
                                    env_id,
                                    src_id,
                                    dst_id,
                                    distance=float(distance),
                                    connection_type=conn_type,
                                    bidirectional=bidir,
                                    accessible=accessible,
                                    notes=notes,
                                    actor_role=actor_role,
                                )
                                st.success("Connection saved.")
                                st.rerun()
                            except ValueError as exc:
                                st.error(str(exc))

                    conns = storage.list_connections(env_id)
                    if conns:
                        st.markdown(f"#### Existing Connections ({len(conns)})")
                        for conn in conns:
                            r1, r2, r3 = st.columns([3.5, 1, 1])
                            arrow = "↔" if conn["bidirectional"] else "→"
                            acc_tag = "♿" if conn["accessible"] else "🪜"
                            dis_tag = " (DISABLED)" if conn.get("disabled") else ""
                            r1.write(
                                f"{acc_tag} **{loc_labels.get(conn['source_id'], conn['source_id'])}** {arrow} "
                                f"**{loc_labels.get(conn['target_id'], conn['target_id'])}** · "
                                f"`{conn['distance']:.1f}` ({conn['connection_type']}){dis_tag}"
                            )
                            is_dis = bool(conn.get("disabled", 0))
                            if r2.button("Enable" if is_dis else "Disable", key=f"dis_conn_{conn['connection_id']}"):
                                storage.toggle_connection_disabled(
                                    conn["connection_id"], not is_dis, actor_role=actor_role
                                )
                                st.rerun()
                            if r3.button("Remove", key=f"del_conn_{conn['connection_id']}"):
                                storage.delete_connection(conn["connection_id"], actor_role=actor_role)
                                st.rerun()

                with c_map:
                    slam_maps = storage.list_slam_maps(env_id)
                    any_cal = any(bool(m.get("is_scale_calibrated")) for m in slam_maps)
                    scale_fac = float(slam_maps[0]["scale_factor"]) if slam_maps else 1.0
                    # Reuse already-loaded locations & connections without redundant SQLite queries
                    indoor_map = IndoorMap(
                        name=active_env["name"],
                        building_type=active_env["building_type"],
                        environment_id=env_id,
                        is_scale_calibrated=any_cal,
                        scale_factor=scale_fac,
                    )
                    for loc in locations:
                        indoor_map.add_location(
                            location_id=loc["location_id"],
                            name=loc["name"],
                            floor=loc["floor"],
                            category=loc["category"],
                            description=loc["description"],
                            x=loc["x"],
                            y=loc["y"],
                            z=loc.get("z"),
                            node_source=loc.get("node_source", "manual"),
                            confirmed=bool(loc.get("confirmed", 1)),
                            map_id=loc.get("map_id", ""),
                            qr_code=loc.get("qr_code", ""),
                        )
                    for edge in conns:
                        if edge["source_id"] in indoor_map.locations and edge["target_id"] in indoor_map.locations:
                            indoor_map.connect(
                                location_a=edge["source_id"],
                                location_b=edge["target_id"],
                                distance=edge["distance"],
                                connection_type=edge["connection_type"],
                                bidirectional=edge["bidirectional"],
                                accessible=edge["accessible"],
                                notes=edge["notes"],
                                disabled=bool(edge.get("disabled", 0)),
                                node_source=edge.get("node_source", "manual"),
                                confirmed=bool(edge.get("confirmed", 1)),
                            )

                    isolated = indoor_map.find_isolated_locations()
                    components_list = indoor_map.get_connected_components()
                    adm_ok, adm_msgs = indoor_map.validate_heuristic_admissibility()
                    if isolated:
                        st.warning(
                            "Isolated locations (unreachable): "
                            + ", ".join(indoor_map.locations[lid]["name"] for lid in isolated)
                        )
                    elif len(components_list) > 1:
                        st.warning(f"Map graph has {len(components_list)} disconnected sub-graphs.")
                    else:
                        st.success("All registered locations belong to a connected map graph.")
                    if not adm_ok:
                        st.warning("A* heuristic admissibility notice: " + "; ".join(adm_msgs[:3]))

                    st.markdown("##### Interactive Floor-Plan Editor (Drag Nodes / Click-Connect Edges)")
                    pv1, pv2, pv3 = st.columns([1.2, 1.4, 1.4])
                    preview_on = pv1.toggle("Preview A* Path", value=False, key=f"ed_pv_on_{env_id}")
                    preview_route: list[str] = []
                    if preview_on and len(loc_ids) >= 2:
                        pv_src = pv2.selectbox(
                            "Start", loc_ids, format_func=lambda x: loc_labels[x], key=f"ed_pv_s_{env_id}"
                        )
                        pv_dst = pv3.selectbox(
                            "Dest",
                            loc_ids,
                            index=min(1, len(loc_ids) - 1),
                            format_func=lambda x: loc_labels[x],
                            key=f"ed_pv_d_{env_id}",
                        )
                        if pv_src != pv_dst:
                            pv_plan = indoor_map.plan_route(pv_src, pv_dst, algorithm="A*")
                            if pv_plan["found"]:
                                preview_route = pv_plan["route"]
                            else:
                                st.caption(f"Route preview: {pv_plan['message']}")

                    ed_nodes = [
                        {
                            "id": loc["location_id"],
                            "name": loc["name"],
                            "category": loc.get("category", "Room"),
                            "floor": loc.get("floor", "Ground"),
                            "x": float(loc["x"]) if loc.get("x") is not None else float(idx * 2.0),
                            "y": float(loc["y"]) if loc.get("y") is not None else 0.0,
                            "confirmed": bool(loc.get("confirmed", 1)),
                        }
                        for idx, loc in enumerate(locations)
                    ]
                    ed_edges = [
                        {
                            "u": c["source_id"],
                            "v": c["target_id"],
                            "type": c.get("connection_type", "corridor"),
                            "accessible": bool(c.get("accessible", 1)),
                            "disabled": bool(c.get("disabled", 0)),
                        }
                        for c in conns
                    ]
                    occ_arg = None
                    if slam_maps:
                        occ_arg = _cached_slam_occ_payload(
                            str(slam_maps[0]["map_id"]),
                            str(slam_maps[0].get("updated_at") or slam_maps[0].get("created_at") or ""),
                            str(slam_maps[0]["map_dir"]),
                        )

                    ed_event = map_editor_canvas(
                        ed_nodes,
                        ed_edges,
                        occupancy=occ_arg,
                        route=preview_route,
                        unit_label="m (calibrated)" if any_cal else "rel. units",
                        key=f"editor_{env_id}",
                    )
                    if isinstance(ed_event, dict):
                        last_seq = st.session_state.get(f"editor_seq_{env_id}")
                        if ed_event.get("seq") != last_seq:
                            st.session_state[f"editor_seq_{env_id}"] = ed_event.get("seq")
                            if ed_event.get("action") == "move_node":
                                storage.update_location(
                                    ed_event["location_id"],
                                    x=float(ed_event["x"]),
                                    y=float(ed_event["y"]),
                                    confirmed=True,
                                    actor_role=actor_role,
                                )
                                st.rerun()
                            elif ed_event.get("action") == "add_edge":
                                s_loc = indoor_map.locations.get(ed_event["source_id"])
                                t_loc = indoor_map.locations.get(ed_event["target_id"])
                                d_val = 2.0
                                if s_loc and t_loc and s_loc.get("x") is not None and t_loc.get("x") is not None:
                                    d_val = max(0.5, float(np.hypot(t_loc["x"] - s_loc["x"], t_loc["y"] - s_loc["y"])))
                                storage.add_connection(
                                    env_id,
                                    ed_event["source_id"],
                                    ed_event["target_id"],
                                    distance=round(d_val, 2),
                                    confirmed=True,
                                    actor_role=actor_role,
                                )
                                st.rerun()

                    if st.checkbox("Show Printable Static Figure (optional)", value=False, key=f"ed_static_{env_id}"):
                        fig = visualization.indoor_map_figure(
                            indoor_map,
                            primary_route=preview_route or None,
                            title=f"{active_env['name']} — Indoor Map Graph",
                        )
                        st.pyplot(fig)
                        plt.close(fig)


def render_analytics_history(
    storage: StorageManager, active_env: dict[str, Any] | None, vision_settings: dict[str, Any]
) -> None:
    st.subheader("Analytics & Navigation History")

    env_id = active_env["environment_id"] if active_env else None
    h1, h2 = st.columns([3, 1])
    h1.markdown("#### Persistent Localization & Routing History")
    if h2.button("Clear History", disabled=not bool(storage.list_history(env_id, limit=1))):
        storage.clear_history(env_id)
        st.success("Cleared navigation history.")
        st.rerun()

    history = storage.list_history(env_id, limit=100)
    if history:
        df = pd.DataFrame(history)[
            [
                "timestamp",
                "event_type",
                "source_id",
                "destination_id",
                "predicted_location_id",
                "confidence",
                "status",
                "details",
            ]
        ]
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button(
            "Download History CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="navigation_history.csv",
            mime="text/csv",
        )
    else:
        st.info("No navigation history recorded yet.")

    if active_env is not None:
        st.divider()
        st.markdown(f"#### Environment Graph Breakdown: {active_env['name']}")
        locs = storage.list_locations(active_env["environment_id"])
        conns = storage.list_connections(active_env["environment_id"])
        if locs:
            loc_df = pd.DataFrame(locs)
            c1, c2 = st.columns(2)
            with c1:
                st.write("**Locations by Floor**")
                st.dataframe(
                    loc_df["floor"].value_counts().rename_axis("Floor").reset_index(name="Count"),
                    hide_index=True,
                    width="stretch",
                )
            with c2:
                st.write("**Locations by Category**")
                st.dataframe(
                    loc_df["category"].value_counts().rename_axis("Category").reset_index(name="Count"),
                    hide_index=True,
                    width="stretch",
                )
        if conns:
            conn_df = pd.DataFrame(conns)
            st.write(f"**Total Connections:** {len(conn_df)} · **Accessible:** {int(conn_df['accessible'].sum())}")

    st.divider()
    st.markdown("#### Local Frame Vision Analytics")
    result = st.session_state.get("analysis_result") or st.session_state.get("last_local_check")
    if not result:
        st.info(
            "Run an analysis in **Navigate Indoor Map** or **Local Obstacle Avoidance** to inspect frame analytics."
        )
    else:
        a, b, c, d = st.columns(4)
        a.metric("Detected Objects", result["detections"]["total"])
        b.metric("Blocked Grid Cells", result["free_space"]["blocked_cells"])
        c.metric("Local Path Cost", f"{pathfinding.path_cost(result['path']):.1f}")
        d.metric("Processing FPS", f"{result['fps']:.2f}")

        if result["detections"]["counts"]:
            fig, ax = plt.subplots(figsize=(8, 3))
            fig.patch.set_facecolor("#ffffff")
            ax.set_facecolor("#f8fafc")
            counts = result["detections"]["counts"]
            ax.bar(list(counts.keys()), list(counts.values()), color="#1d4ed8")
            ax.set_ylabel("Count", color="#0f294a")
            ax.tick_params(axis="x", rotation=30, colors="#334155")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        if result["start"] and result["goal"]:
            diag = vision_settings["diagonal"]
            astar_path = pathfinding.astar(result["free_space"]["occupancy"], result["start"], result["goal"], diag)
            dijkstra_path = pathfinding.dijkstra(
                result["free_space"]["occupancy"], result["start"], result["goal"], diag
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Algorithm": "A*",
                            "Path cells": len(astar_path),
                            "Cost": round(pathfinding.path_cost(astar_path), 2),
                        },
                        {
                            "Algorithm": "Dijkstra",
                            "Path cells": len(dijkstra_path),
                            "Cost": round(pathfinding.path_cost(dijkstra_path), 2),
                        },
                    ]
                ),
                hide_index=True,
                width="stretch",
            )


def render_settings(
    storage: StorageManager,
    vision_settings: dict[str, Any],
    actor_role: str = "admin",
) -> None:
    st.subheader("Settings & System Diagnostics")
    caps = check_runtime_capabilities()

    if actor_role == "admin":
        st.markdown("#### User & Role Management (Admin)")
        u1, u2 = st.columns(2, gap="large")
        with u1:
            with st.form("admin_create_user_form", clear_on_submit=True):
                nu = st.text_input("Username", key="adm_new_u")
                npw = st.text_input("Password (min 6 chars)", type="password", key="adm_new_p")
                nrole = st.selectbox("Role", ["user", "admin"], key="adm_new_r")
                if st.form_submit_button("Create Account", type="primary"):
                    try:
                        storage.create_user(nu, npw, role=nrole, actor_role=actor_role)
                        st.success(f"Created `{nrole}` account **{nu}**.")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))
        with u2:
            users = storage.list_users(actor_role=actor_role)
            if users:
                st.dataframe(
                    pd.DataFrame(users)[["username", "role", "created_at"]],
                    hide_index=True,
                    width="stretch",
                )
        st.divider()

    st.markdown("#### Visual Localization (ORB) Parameters")
    current = st.session_state.get("loc_settings", {})
    with st.form("loc_settings_form"):
        s1, s2 = st.columns(2)
        conf_thresh = s1.slider(
            "Minimum localization confidence threshold",
            0.10,
            0.85,
            float(current.get("confidence_threshold", CONFIG.localization_confidence_threshold)),
            0.05,
        )
        min_matches = s2.slider(
            "Minimum good ORB matches",
            4,
            40,
            int(current.get("min_good_matches", CONFIG.min_good_matches)),
            1,
        )
        s3, s4 = st.columns(2)
        lowe_ratio = s3.slider(
            "Lowe's ratio test threshold",
            0.55,
            0.90,
            float(current.get("lowe_ratio", CONFIG.lowe_ratio)),
            0.05,
        )
        max_feat = s4.slider(
            "Max ORB features per image",
            250,
            2500,
            int(current.get("max_features", CONFIG.orb_max_features)),
            250,
        )
        use_clahe = st.checkbox(
            "Enable CLAHE lighting normalization",
            value=bool(current.get("use_clahe", True)),
        )
        if st.form_submit_button("Apply Localization Settings", type="primary"):
            st.session_state["loc_settings"] = {
                "confidence_threshold": conf_thresh,
                "min_good_matches": min_matches,
                "lowe_ratio": lowe_ratio,
                "max_features": max_feat,
                "use_clahe": use_clahe,
            }
            st.success("Localization settings updated.")

    st.divider()
    st.markdown("#### Walking Pace & Step Estimator")
    walk_cur = st.session_state.get("walk_settings", {})
    with st.form("walk_settings_form"):
        w1, w2, w3 = st.columns(3)
        w_speed = w1.slider(
            "Walking speed (m/s)",
            0.40,
            1.60,
            float(walk_cur.get("speed_mps", 0.80)),
            0.05,
        )
        w_prof = w2.selectbox(
            "Stride profile",
            ["men", "women"],
            index=0 if walk_cur.get("profile", "men") == "men" else 1,
        )
        w_size = w3.number_input(
            "UK Shoe Size (for stride estimate)",
            min_value=2.0,
            max_value=15.5,
            value=float(walk_cur.get("uk_shoe_size", 8.0)),
            step=0.5,
        )
        if st.form_submit_button("Apply Walking Settings"):
            st.session_state["walk_settings"] = {
                "speed_mps": w_speed,
                "profile": w_prof,
                "uk_shoe_size": w_size,
            }
            st.success("Walking pace & step settings updated.")

    st.divider()
    st.markdown("#### Vision & Grid Configuration")
    st.write(f"- **YOLO model:** `{vision_settings['model_name']}` · Confidence `{vision_settings['confidence']:.2f}`")
    st.write(f"- **SegFormer model:** `{CONFIG.segmentation_model}` · Enabled: `{vision_settings['use_segmentation']}`")
    st.write(f"- **Depth model:** `{CONFIG.depth_model}` · Enabled: `{vision_settings['use_depth']}`")
    st.write(
        f"- **Local occupancy grid:** `{vision_settings['grid_rows']} × {vision_settings['grid_cols']}` · "
        f"Planner: `{vision_settings['local_algorithm']}` · Diagonal: `{vision_settings['diagonal']}`"
    )

    st.divider()
    st.markdown("#### Storage & Dependency Diagnostics")
    db_size_kb = Path(storage.db_path).stat().st_size / 1024.0 if Path(storage.db_path).exists() else 0.0
    st.write(f"- **SQLite database:** `{storage.db_path}` ({db_size_kb:.1f} KB)")
    st.write(f"- **Reference images folder:** `{storage.images_dir}`")
    st.write(f"- **OpenCV / ORB:** `{'Available' if caps['opencv_orb'] else 'Unavailable'}`")
    st.write(f"- **pycolmap SfM / SLAM:** `{'Available' if caps.get('pycolmap') else 'Not installed'}`")
    st.write(
        f"- **OCR (EasyOCR / PaddleOCR):** `{'EasyOCR ready' if caps.get('ocr_easyocr') else ('PaddleOCR ready' if caps.get('ocr_paddleocr') else 'Not installed')}`"
    )
    st.write(f"- **Ultralytics YOLO:** `{'Installed' if caps['yolo'] else 'Not installed (optional)'}`")
    st.write(f"- **Transformers / PyTorch:** `{'Installed' if caps['segmentation'] else 'Not installed (optional)'}`")
    st.write(f"- **WebRTC Live Stream:** `{'Installed' if caps['webrtc'] else 'Not installed (optional)'}`")
    st.write(f"- **Compute Device:** `{caps['device']}`")
    st.caption(
        "Install optional vision weights with `pip install -r requirements-vision.txt` "
        "and browser WebRTC streaming with `pip install -r requirements-live.txt`."
    )
