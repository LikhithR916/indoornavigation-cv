"""Streamlit page renderers for the AI-Powered Indoor Navigation System."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from config import BUILDING_TYPES, CONFIG, CONNECTION_TYPES, LOCATION_CATEGORIES
from modules import camera, pathfinding, visualization
from modules.localization import LocalizationConfig, ORBVisualLocalizer, build_reference_records
from modules.pipeline import (
    COCO_CLASSES,
    DEFAULT_OBSTACLE_CLASSES,
    analyze_local_frame,
    check_runtime_capabilities,
)
from modules.storage import StorageManager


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
            c1.info("Segmentation is unavailable or disabled. Enable it in the sidebar when `requirements-vision.txt` is installed.")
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


def render_dashboard(storage: StorageManager, active_env: dict[str, Any] | None) -> None:
    st.subheader("System Dashboard")
    caps = check_runtime_capabilities()
    envs = storage.list_environments()

    if active_env is not None:
        summary = storage.get_environment_summary(active_env["environment_id"])
        indoor_map = storage.load_indoor_map(active_env["environment_id"])
        isolated = indoor_map.find_isolated_locations()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Active Environment", active_env["name"], delta=active_env["building_type"])
        c2.metric("Registered Locations", summary["locations"])
        c3.metric("Reference Images", summary["images"])
        c4.metric(
            "Map Connections",
            summary["connections"],
            delta=f"{len(isolated)} isolated" if isolated else "Connected",
            delta_color="inverse" if isolated else "normal",
        )
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Environments", len(envs))
        c2.metric("Registered Locations", 0)
        c3.metric("Reference Images", 0)
        c4.metric("Map Connections", 0)

    st.markdown("### Runtime Capabilities")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("ORB Localization", "Ready" if caps["opencv_orb"] else "Missing")
    k2.metric("YOLO Detection", "Ready" if caps["yolo"] else "Optional")
    k3.metric("SegFormer", "Ready" if caps["segmentation"] else "Optional")
    k4.metric("Depth Anything V2", "Ready" if caps["depth"] else "Optional")
    k5.metric("Compute Device", caps["device"])

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.markdown(
            """
            <div class="status-card">
            <h4>Two-Layer Indoor Navigation Architecture</h4>
            <p><b>1. Building-Scale Navigation (Map + Visual Localization):</b>
            Register any indoor building, upload reference photos of rooms/corridors/junctions, connect paths with distances,
            identify where the user is via ORB feature matching, and plan Dijkstra or A* routes with step-by-step directions and rerouting.</p>
            <p><b>2. Local Obstacle Avoidance (Camera Frame Vision):</b>
            Analyze the live or uploaded camera frame using YOLO object detection, optional semantic segmentation, relative depth,
            and an occupancy grid to warn about obstacles directly in front of the user.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown("### Setup Checklist")
        has_env = active_env is not None
        summary = storage.get_environment_summary(active_env["environment_id"]) if active_env else {"locations": 0, "images": 0, "connections": 0}
        steps_status = [
            ("Create or select an indoor environment", has_env),
            ("Register locations (rooms, corridors, junctions)", summary["locations"] >= 2),
            ("Upload reference images for visual localization", summary["images"] >= 1),
            ("Connect locations with corridors / doors / stairs", summary["connections"] >= 1),
            ("Open 'Navigate Indoor Map' to localize & route", bool(st.session_state.get("active_route_plan"))),
        ]
        for label, done in steps_status:
            icon = "✅" if done else "⬜"
            st.write(f"{icon} {label}")

    st.markdown("### Recent Navigation & Localization Activity")
    history = storage.list_history(active_env["environment_id"] if active_env else None, limit=10)
    if history:
        df = pd.DataFrame(history)[["timestamp", "event_type", "status", "confidence", "details"]]
        df["confidence"] = df["confidence"].map(lambda v: f"{v:.1%}" if v else "—")
        st.dataframe(df, hide_index=True, width="stretch")
    else:
        st.info("No localization or routing events recorded yet. Go to **Environment & Map Manager** to register an environment or **Navigate Indoor Map** to start.")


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
        st.warning(f"Environment **{active_env['name']}** has no locations yet. Add locations in **Environment & Map Manager**.")
        return

    loc_labels = {loc["location_id"]: f"{loc['name']} (Floor: {loc['floor']})" for loc in locations}
    loc_ids = list(loc_labels.keys())

    col_left, col_right = st.columns([1.05, 1.25], gap="large")

    with col_left:
        st.markdown("#### 1. Identify Current Location")
        loc_mode = st.radio(
            "Start position method",
            ["Visual Localization (Camera / Image)", "Manual Starting Location"],
            horizontal=True,
            key="nav_loc_mode",
        )

        frame_rgb = None
        frame_label = ""
        if loc_mode == "Visual Localization (Camera / Image)":
            frame_rgb, frame_label = _capture_frame_input("indoor_nav")
            if frame_rgb is not None:
                st.image(frame_rgb, caption=f"Query input: {frame_label}", width="stretch")

        st.markdown("#### 2. Select Destination & Planner")
        default_dest_idx = min(1, len(loc_ids) - 1)
        prev_dest = st.session_state.get("selected_destination_id")
        if prev_dest in loc_ids:
            default_dest_idx = loc_ids.index(prev_dest)

        dest_id = st.selectbox(
            "Destination",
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

        p1, p2 = st.columns(2)
        map_algo = p1.selectbox("Map routing algorithm", ["A*", "Dijkstra"], key="nav_map_algo")
        accessible_only = p2.toggle("Accessible / step-free only", value=False, key="nav_accessible_only")

        btn_label = "Localize, Route & Check Obstacles" if loc_mode == "Visual Localization (Camera / Image)" else "Plan Route"
        if st.button(btn_label, type="primary", width="stretch"):
            if loc_mode == "Visual Localization (Camera / Image)":
                if frame_rgb is None:
                    st.error("Provide an image, camera photo, webcam snapshot, or video frame first.")
                else:
                    localizer = _get_localizer()
                    references = build_reference_records(storage, env_id, localizer)
                    with st.spinner("Matching visual features and checking local obstacles…"):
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

                    if loc_res["localized"]:
                        curr_id = loc_res["location_id"]
                        st.session_state["current_location_id"] = curr_id
                        active_plan = st.session_state.get("active_route_plan")
                        active_env_id = st.session_state.get("active_route_env_id")
                        if (
                            active_plan
                            and active_plan.get("found")
                            and active_env_id == env_id
                            and active_plan.get("route", [None])[-1] == dest_id
                        ):
                            dev = indoor_map.check_route_deviation(
                                active_plan["route"],
                                curr_id,
                                destination_id=dest_id,
                                algorithm=map_algo,
                                accessible_only=accessible_only,
                            )
                            st.session_state["deviation_report"] = dev
                            if dev["plan"]:
                                st.session_state["active_route_plan"] = dev["plan"]
                            storage.record_history(
                                env_id,
                                event_type="reroute" if dev["deviated"] else ("arrival" if dev["status"] == "arrived" else "localization"),
                                source_id=curr_id,
                                destination_id=dest_id,
                                predicted_location_id=curr_id,
                                confidence=loc_res["confidence"],
                                status=dev["status"],
                                details=dev["message"],
                            )
                        else:
                            plan = indoor_map.plan_route(
                                curr_id, dest_id, algorithm=map_algo, accessible_only=accessible_only
                            )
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
                        manual_source_id, dest_id, algorithm=map_algo, accessible_only=accessible_only
                    )
                    st.session_state["current_location_id"] = manual_source_id
                    st.session_state["active_route_plan"] = plan
                    st.session_state["active_route_env_id"] = env_id
                    st.session_state["deviation_report"] = None
                    storage.record_history(
                        env_id,
                        event_type="route_planned_manual",
                        source_id=manual_source_id,
                        destination_id=dest_id,
                        status=plan["status"],
                        details=f"Manual start: {loc_labels[manual_source_id]} -> {loc_labels[dest_id]}",
                    )

        # Localization diagnostic card
        loc_res = st.session_state.get("last_localization")
        if loc_res and loc_mode == "Visual Localization (Camera / Image)":
            st.markdown("#### Localization Result")
            if loc_res["localized"]:
                st.success(
                    f"**Identified Location:** {loc_res['location_name']} "
                    f"(Confidence: **{loc_res['confidence']:.1%}**, "
                    f"Matches: **{loc_res['good_matches']}**, Inliers: **{loc_res['inliers']}**)"
                )
            else:
                st.error(f"**{loc_res['status']}** — {loc_res['reason']}")

            q = loc_res["quality"]
            qm1, qm2, qm3, qm4 = st.columns(4)
            qm1.metric("Quality", f"{q['quality_score']:.0%}")
            qm2.metric("Sharpness", f"{q['blur_score']:.0f}")
            qm3.metric("Brightness", f"{q['brightness']:.0f}")
            qm4.metric("Keypoints", q["query_keypoints"])

            if loc_res["candidates"]:
                with st.expander("Top Candidate Locations", expanded=not loc_res["localized"]):
                    cand_df = pd.DataFrame(loc_res["candidates"])
                    cand_df["confidence"] = cand_df["confidence"].map(lambda v: f"{v:.1%}")
                    st.dataframe(cand_df, hide_index=True, width="stretch")

            if loc_res.get("best_file_path") and st.session_state.get("last_query_frame") is not None:
                ref_rgb = storage.load_image_rgb(loc_res["best_file_path"])
                if ref_rgb is not None:
                    with st.expander("Visual Feature Match Preview"):
                        match_vis = visualization.draw_localization_matches(
                            st.session_state["last_query_frame"],
                            ref_rgb,
                            loc_res.get("query_keypoints_xy"),
                            loc_res.get("best_ref_keypoints_xy"),
                            loc_res.get("best_matched_pairs", []),
                        )
                        st.image(
                            match_vis,
                            caption=f"Top ORB matches vs {loc_res.get('best_angle_label', 'Reference')}",
                            width="stretch",
                        )

    with col_right:
        st.markdown("#### 3. Route Map & Step-by-Step Directions")
        dev = st.session_state.get("deviation_report")
        if dev:
            if dev["status"] == "arrived":
                st.success(f"🎉 {dev['message']}")
            elif dev["deviated"]:
                st.warning(f"🔄 {dev['message']}")
            elif dev["status"] == "on_route":
                st.info(f"🧭 {dev['message']}")

        plan = (
            st.session_state.get("active_route_plan")
            if st.session_state.get("active_route_env_id") == env_id
            else None
        )
        curr_loc_id = st.session_state.get("current_location_id")

        if plan:
            if plan["found"]:
                m1, m2, m3 = st.columns(3)
                m1.metric("Total Cost / Distance", f"{plan['total_distance']:.1f} units")
                m2.metric("Stops", len(plan["route"]))
                m3.metric("Alternatives", len(plan.get("alternatives", [])))

                alt_routes = [alt["route"] for alt in plan.get("alternatives", [])]
                fig = visualization.indoor_map_figure(
                    indoor_map,
                    primary_route=plan["route"],
                    alternative_routes=alt_routes,
                    current_location_id=curr_loc_id,
                    destination_id=dest_id,
                )
                st.pyplot(fig)
                plt.close(fig)

                st.markdown("**Step-by-Step Building Directions**")
                for idx, step in enumerate(plan["directions"], start=1):
                    st.write(f"**{idx}.** {step}")

                if plan.get("alternatives"):
                    with st.expander(f"Alternative Routes ({len(plan['alternatives'])})"):
                        for idx, alt in enumerate(plan["alternatives"], start=1):
                            st.markdown(f"**Alternative {idx}** — Total distance: **{alt['total_distance']:.1f} units**")
                            st.write(" → ".join(alt["route_names"]))
                            for s_idx, step in enumerate(alt["directions"], start=1):
                                st.caption(f"{s_idx}. {step}")
            else:
                st.error(plan["message"])
                fig = visualization.indoor_map_figure(
                    indoor_map,
                    current_location_id=curr_loc_id,
                    destination_id=dest_id,
                )
                st.pyplot(fig)
                plt.close(fig)
        else:
            fig = visualization.indoor_map_figure(
                indoor_map,
                current_location_id=curr_loc_id,
                destination_id=dest_id,
            )
            st.pyplot(fig)
            plt.close(fig)
            st.info("Localize from an image/camera or choose a manual starting location and click **Plan Route**.")

        local_obs = st.session_state.get("last_local_check")
        if local_obs is not None:
            st.divider()
            st.markdown("#### 4. Local Camera View — Obstacle & Free-Space Safety")
            safety = local_obs["safety"]
            if safety["severity"] == "danger":
                st.error(f"⛔ **Obstacle Warning:** {safety['alert']}")
            elif safety["severity"] == "warning":
                st.warning(f"⚠️ **Caution:** {safety['alert']}")
            else:
                st.success(f"✅ **Local Forward View Clear:** {safety['alert']}")

            with st.expander("Inspect Local Frame Detections, Free Space & Grid Path"):
                _render_local_analysis_tabs(local_obs)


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

        result = st.session_state.get("analysis_result")
        current_key = hashlib.sha1(frame_rgb.tobytes()).hexdigest()
        if result and result.get("frame_key") == current_key:
            _render_local_analysis_tabs(result)
        elif result:
            st.info("The selected frame changed. Click **Analyze Selected Frame** to refresh detections and replan.")


def render_map_manager(storage: StorageManager, active_env: dict[str, Any] | None) -> None:
    st.subheader("Environment & Indoor Map Manager")
    tabs = st.tabs(["Environments & Import/Export", "Locations & Reference Images", "Connections & Map Preview"])

    # --- Tab 1: Environments ---
    with tabs[0]:
        c_create, c_manage = st.columns(2, gap="large")
        with c_create:
            st.markdown("#### Register New Indoor Environment")
            with st.form("create_env_form", clear_on_submit=True):
                env_name = st.text_input("Environment Name", placeholder="e.g. City General Hospital / Terminal 2")
                env_type = st.selectbox("Building Type", list(BUILDING_TYPES))
                env_desc = st.text_area("Description (optional)", placeholder="Floors, wings, or notes about this building.")
                if st.form_submit_button("Create Environment", type="primary"):
                    try:
                        created = storage.create_environment(env_name, env_type, env_desc)
                        st.session_state["selected_env_id"] = created["environment_id"]
                        st.success(f"Created environment **{created['name']}**.")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

        with c_manage:
            st.markdown("#### Edit or Delete Active Environment")
            if active_env is None:
                st.info("Select or create an environment to edit.")
            else:
                with st.form("edit_env_form"):
                    new_name = st.text_input("Name", value=active_env["name"])
                    idx = list(BUILDING_TYPES).index(active_env["building_type"]) if active_env["building_type"] in BUILDING_TYPES else len(BUILDING_TYPES) - 1
                    new_type = st.selectbox("Building Type", list(BUILDING_TYPES), index=idx)
                    new_desc = st.text_area("Description", value=active_env["description"])
                    if st.form_submit_button("Save Changes"):
                        try:
                            storage.update_environment(active_env["environment_id"], new_name, new_type, new_desc)
                            st.success("Environment updated.")
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))

                with st.expander("Danger Zone: Delete Environment"):
                    st.warning("Deleting an environment permanently removes all its locations, reference images, connections, and history.")
                    if st.button("Confirm Delete Environment", type="secondary"):
                        storage.delete_environment(active_env["environment_id"])
                        st.session_state.pop("selected_env_id", None)
                        st.success("Environment deleted.")
                        st.rerun()

        st.divider()
        e_col, i_col = st.columns(2, gap="large")
        with e_col:
            st.markdown("#### Export Map (JSON)")
            if active_env is not None:
                json_data = storage.export_environment_json(active_env["environment_id"])
                st.download_button(
                    "Download Environment Map JSON",
                    data=json_data,
                    file_name=f"{active_env['environment_id']}_map.json",
                    mime="application/json",
                )
            else:
                st.caption("Select an environment to export.")
        with i_col:
            st.markdown("#### Import Map (JSON)")
            uploaded_json = st.file_uploader("Upload exported map JSON", type=["json"], key="import_map_json")
            override_name = st.text_input("Imported environment name (optional)", key="import_env_name")
            if uploaded_json is not None and st.button("Import Map JSON"):
                try:
                    imported = storage.import_environment_json(
                        uploaded_json.getvalue().decode("utf-8"),
                        new_name=override_name.strip() or None,
                    )
                    st.session_state["selected_env_id"] = imported["environment_id"]
                    st.success(f"Imported environment **{imported['name']}**.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Import failed: {exc}")

    # --- Tab 2: Locations & Reference Images ---
    with tabs[1]:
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
                            cat_idx = list(LOCATION_CATEGORIES).index(selected_loc["category"]) if selected_loc["category"] in LOCATION_CATEGORIES else len(LOCATION_CATEGORIES) - 1
                            ed_cat = st.selectbox("Category", list(LOCATION_CATEGORIES), index=cat_idx)
                            ed_desc = st.text_input("Description", value=selected_loc["description"])
                            ec1, ec2 = st.columns(2)
                            ed_x = ec1.number_input("X", value=float(selected_loc["x"]) if selected_loc["x"] is not None else 0.0)
                            ed_y = ec2.number_input("Y", value=float(selected_loc["y"]) if selected_loc["y"] is not None else 0.0)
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
                                    )
                                    st.success("Location updated.")
                                    st.rerun()
                                except ValueError as exc:
                                    st.error(str(exc))
                        if st.button("Delete This Location", key="del_loc_btn"):
                            storage.delete_location(selected_loc_id)
                            st.success("Location deleted.")
                            st.rerun()

                    st.markdown(f"#### Reference Images for **{selected_loc['name']}**")
                    st.caption("Upload multiple angles (e.g., Front, Left, Corridor View) for reliable ORB localization.")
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
                                    rgb = camera.image_from_bytes(f.getvalue())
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
                                rgb = storage.load_image_rgb(ref["file_path"])
                                if rgb is not None:
                                    st.image(rgb, width="stretch")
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
    with tabs[2]:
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
                        dst_id = st.selectbox("To", loc_ids, index=min(1, len(loc_ids) - 1), format_func=lambda x: loc_labels[x], key="conn_dst")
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
                                )
                                st.success("Connection saved.")
                                st.rerun()
                            except ValueError as exc:
                                st.error(str(exc))

                    conns = storage.list_connections(env_id)
                    if conns:
                        st.markdown(f"#### Existing Connections ({len(conns)})")
                        for conn in conns:
                            r1, r2 = st.columns([4, 1])
                            arrow = "↔" if conn["bidirectional"] else "→"
                            acc_tag = "♿" if conn["accessible"] else "🪜"
                            r1.write(
                                f"{acc_tag} **{loc_labels.get(conn['source_id'], conn['source_id'])}** {arrow} "
                                f"**{loc_labels.get(conn['target_id'], conn['target_id'])}** · "
                                f"`{conn['distance']:.1f}` ({conn['connection_type']})"
                            )
                            if r2.button("Remove", key=f"del_conn_{conn['connection_id']}"):
                                storage.delete_connection(conn["connection_id"])
                                st.rerun()

                with c_map:
                    indoor_map = storage.load_indoor_map(env_id)
                    isolated = indoor_map.find_isolated_locations()
                    components = indoor_map.get_connected_components()
                    if isolated:
                        st.warning(
                            "Isolated locations (unreachable): "
                            + ", ".join(indoor_map.locations[lid]["name"] for lid in isolated)
                        )
                    elif len(components) > 1:
                        st.warning(f"Map graph has {len(components)} disconnected sub-graphs.")
                    else:
                        st.success("All registered locations belong to a connected map graph.")

                    fig = visualization.indoor_map_figure(indoor_map, title=f"{active_env['name']} — Indoor Map Graph")
                    st.pyplot(fig)
                    plt.close(fig)


def render_analytics_history(storage: StorageManager, active_env: dict[str, Any] | None, vision_settings: dict[str, Any]) -> None:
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
        df = pd.DataFrame(history)[["timestamp", "event_type", "source_id", "destination_id", "predicted_location_id", "confidence", "status", "details"]]
        st.dataframe(df, hide_index=True, width="stretch")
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
        st.info("Run an analysis in **Navigate Indoor Map** or **Local Obstacle Avoidance** to inspect frame analytics.")
    else:
        a, b, c, d = st.columns(4)
        a.metric("Detected Objects", result["detections"]["total"])
        b.metric("Blocked Grid Cells", result["free_space"]["blocked_cells"])
        c.metric("Local Path Cost", f"{pathfinding.path_cost(result['path']):.1f}")
        d.metric("Processing FPS", f"{result['fps']:.2f}")

        if result["detections"]["counts"]:
            fig, ax = plt.subplots(figsize=(8, 3))
            counts = result["detections"]["counts"]
            ax.bar(list(counts.keys()), list(counts.values()), color="#38bdf8")
            ax.set_ylabel("Count")
            ax.tick_params(axis="x", rotation=30)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        if result["start"] and result["goal"]:
            diag = vision_settings["diagonal"]
            astar_path = pathfinding.astar(result["free_space"]["occupancy"], result["start"], result["goal"], diag)
            dijkstra_path = pathfinding.dijkstra(result["free_space"]["occupancy"], result["start"], result["goal"], diag)
            st.dataframe(
                pd.DataFrame([
                    {"Algorithm": "A*", "Path cells": len(astar_path), "Cost": round(pathfinding.path_cost(astar_path), 2)},
                    {"Algorithm": "Dijkstra", "Path cells": len(dijkstra_path), "Cost": round(pathfinding.path_cost(dijkstra_path), 2)},
                ]),
                hide_index=True,
                width="stretch",
            )


def render_settings(storage: StorageManager, vision_settings: dict[str, Any]) -> None:
    st.subheader("Settings & System Diagnostics")
    caps = check_runtime_capabilities()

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
    st.write(f"- **Ultralytics YOLO:** `{'Installed' if caps['yolo'] else 'Not installed (optional)'}`")
    st.write(f"- **Transformers / PyTorch:** `{'Installed' if caps['segmentation'] else 'Not installed (optional)'}`")
    st.write(f"- **WebRTC Live Stream:** `{'Installed' if caps['webrtc'] else 'Not installed (optional)'}`")
    st.write(f"- **Compute Device:** `{caps['device']}`")
    st.caption(
        "Install optional vision weights with `pip install -r requirements-vision.txt` "
        "and browser WebRTC streaming with `pip install -r requirements-live.txt`."
    )
