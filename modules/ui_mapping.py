"""Admin UI pages for camera calibration, video-to-SLAM mapping, metric scale, OCR review, and multi-floor linking."""

from __future__ import annotations

import json
import time
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from config import CONFIG, VIDEOS_DIR
from modules import camera
from modules.auth import PermissionDeniedError
from modules.calibration import calibrate_from_checkerboard_images, calibrate_from_video
from modules.jobs import JobManager
from modules.ocr import available_ocr_backends, evaluate_ocr_predictions, get_ocr_backend, matches_room_patterns
from modules.scale import (
    ARUCO_DICTS,
    apply_scale_to_map,
    calibrate_scale_two_points,
    detect_aruco_scale,
    evaluate_scale_error,
)
from modules.security import UploadValidationError, safe_resolve_under, validate_image_upload, validate_video_upload
from modules.slam.registry import list_available_engines
from modules.storage import StorageManager
from modules.video_pipeline import run_video_to_map_pipeline


def render_video_mapping_page(
    storage: StorageManager,
    jobs: JobManager,
    active_env: dict[str, Any] | None,
    actor_role: str,
) -> None:
    st.subheader("Walkthrough Video -> 2D/3D Map Builder")
    if actor_role != "admin":
        st.error("Admin role required to calibrate cameras, process walkthrough videos, or edit maps.")
        return

    if active_env is None:
        st.info("Create your first indoor map/building below, then upload a walkthrough video.")
        with st.form("quick_create_map_env", clear_on_submit=True):
            c1, c2 = st.columns(2)
            qname = c1.text_input("Map / Building Name", placeholder="e.g. Science Block Floor 1")
            from config import BUILDING_TYPES

            qtype = c2.selectbox("Building Type", list(BUILDING_TYPES))
            qdesc = st.text_input("Floor / Description (optional)", placeholder="Ground & First Floor corridors")
            if st.form_submit_button("Create Map Workspace", type="primary"):
                try:
                    created = storage.create_environment(qname, qtype, qdesc, actor_role=actor_role)
                    st.session_state["selected_env_id"] = created["environment_id"]
                    st.success(f"Created workspace **{created['name']}**.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
        return

    env_id = active_env["environment_id"]
    tabs = st.tabs(
        [
            "Walkthrough Video -> Map",
            "Camera Calibration",
            "Metric Scale & Error Check",
            "OCR Review & Labelling",
            "Multi-Floor Links",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Camera Calibration (moved to tabs[1])
    # ------------------------------------------------------------------
    with tabs[1]:
        st.markdown("#### Checkerboard Camera Calibration")
        st.caption(
            "Upload 5-20 photos (or a short video) of a printed checkerboard from your recording camera/phone. "
            "If skipped, a documented pinhole fallback is used with lower accuracy."
        )
        c1, c2 = st.columns([1.2, 1], gap="large")
        with c1:
            cam_name = st.text_input("Camera / Phone Profile Name", value="Phone Main 1x", key="cal_cam_name")
            b1, b2, b3 = st.columns(3)
            cols_cnt = int(b1.number_input("Inner corners (cols)", min_value=3, max_value=20, value=9, step=1))
            rows_cnt = int(b2.number_input("Inner corners (rows)", min_value=3, max_value=20, value=6, step=1))
            sq_m = float(
                b3.number_input(
                    "Square size (m)", min_value=0.005, max_value=0.5, value=0.025, step=0.005, format="%.3f"
                )
            )

            cal_mode = st.radio("Calibration Input", ["Checkerboard Photos", "Checkerboard Video"], horizontal=True)
            if cal_mode == "Checkerboard Photos":
                cal_imgs = st.file_uploader(
                    "Upload checkerboard photos",
                    type=["jpg", "jpeg", "png", "bmp", "webp"],
                    accept_multiple_files=True,
                    key="cal_img_files",
                )
                if cal_imgs and st.button("Run Checkerboard Calibration", type="primary"):
                    rgbs: list[np.ndarray] = []
                    for f in cal_imgs:
                        try:
                            data = f.getvalue()
                            validate_image_upload(f.name, data, max_mb=CONFIG.max_image_upload_mb)
                            rgbs.append(camera.image_from_bytes(data))
                        except Exception as exc:
                            st.warning(f"{f.name}: {exc}")
                    res = calibrate_from_checkerboard_images(rgbs, (cols_cnt, rows_cnt), sq_m, camera_name=cam_name)
                    if res.success and res.intrinsics is not None:
                        saved = storage.save_camera_profile(res.intrinsics, actor_role=actor_role)
                        st.success(res.message + f" Saved profile `{saved.camera_id}`.")
                        if res.preview_rgb is not None:
                            st.image(res.preview_rgb, caption="Detected checkerboard corners", width="stretch")
                    else:
                        st.error(res.message)
            else:
                cal_vid = st.file_uploader(
                    "Upload checkerboard video",
                    type=["mp4", "mov", "avi", "mkv", "webm"],
                    key="cal_vid_file",
                )
                if cal_vid and st.button("Calibrate From Video", type="primary"):
                    try:
                        data = cal_vid.getvalue()
                        safe_name = validate_video_upload(cal_vid.name, data, max_mb=CONFIG.max_video_upload_mb)
                        VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
                        tmp_path = safe_resolve_under(VIDEOS_DIR, f"cal_{int(time.time())}_{safe_name}")
                        tmp_path.write_bytes(data)
                        res = calibrate_from_video(tmp_path, (cols_cnt, rows_cnt), sq_m, camera_name=cam_name)
                        tmp_path.unlink(missing_ok=True)
                        if res.success and res.intrinsics is not None:
                            saved = storage.save_camera_profile(res.intrinsics, actor_role=actor_role)
                            st.success(res.message + f" Saved profile `{saved.camera_id}`.")
                        else:
                            st.error(res.message)
                    except UploadValidationError as exc:
                        st.error(str(exc))

        with c2:
            st.markdown("#### Saved Camera Profiles")
            profiles = storage.list_camera_profiles()
            if profiles:
                df = pd.DataFrame(
                    [
                        {
                            "ID": p["camera_id"],
                            "Name": p["name"],
                            "Resolution": f"{p['width']}x{p['height']}",
                            "fx / fy": f"{p['fx']:.1f} / {p['fy']:.1f}",
                            "RMS Err (px)": (
                                f"{p['reprojection_error']:.3f}" if p["reprojection_error"] is not None else "—"
                            ),
                            "Calibrated": p["is_calibrated"],
                        }
                        for p in profiles
                    ]
                )
                st.dataframe(df, hide_index=True, width="stretch")
            else:
                st.info("No saved camera profiles yet. Upload checkerboard photos to calibrate.")

    # ------------------------------------------------------------------
    # Tab 2: Walkthrough Video -> SLAM Map (primary tabs[0])
    # ------------------------------------------------------------------
    with tabs[0]:
        st.markdown(f"#### Build Floor Map From Walkthrough Video — **{active_env['name']}**")
        engines = list_available_engines()
        available_names = [k for k, v in engines.items() if v["available"]]
        if not available_names:
            st.error("No SLAM/SfM engine is available. Install pycolmap.")
            return

        c_form, c_jobs = st.columns([1.25, 1], gap="large")
        with c_form:
            floor_name = st.text_input("Floor / Segment Label", value="Ground", key="slam_floor_label")
            e1, e2 = st.columns(2)
            engine_choice = e1.selectbox(
                "SLAM / SfM Engine",
                list(engines.keys()),
                index=list(engines.keys()).index(available_names[0]),
                format_func=lambda k: f"{k} ({'ready' if engines[k]['available'] else 'unavailable'})",
            )
            profiles = storage.list_camera_profiles()
            cam_options = {"": "Fallback Estimate (uncalibrated warning)"} | {
                p["camera_id"]: f"{p['name']} ({p['width']}x{p['height']})" for p in profiles
            }
            cam_id = e2.selectbox("Camera Profile", list(cam_options.keys()), format_func=lambda k: cam_options[k])
            if not cam_id:
                st.warning("No calibrated camera profile selected — fallback HFOV=65 deg intrinsics will be used.")

            a1, a2 = st.columns(2)
            aruco_dict = a1.selectbox("Optional ArUco Scale Dictionary", ["None"] + list(ARUCO_DICTS.keys()), index=1)
            aruco_size = a2.number_input("ArUco Marker Side (m)", min_value=0.0, max_value=2.0, value=0.20, step=0.02)

            ocr_backends = available_ocr_backends()
            ocr_ready = any(v["available"] for v in ocr_backends.values())
            d_col1, d_col2 = st.columns(2)
            run_ocr = d_col1.checkbox(
                "Run Room Number / Sign OCR on Keyframes", value=ocr_ready, disabled=not ocr_ready
            )
            run_doors = d_col2.checkbox("Detect Visual Doorways & Entrances", value=True)
            saved_pats = active_env.get("ocr_patterns_json")
            default_pats = json.loads(saved_pats) if saved_pats else list(CONFIG.default_room_patterns)
            pat_text = st.text_area(
                "Room/Sign Regex Patterns (one per line)",
                value="\n".join(default_pats),
                height=75,
            )

            vid_file = st.file_uploader(
                "Upload Walkthrough Video (.mp4, .mov, .avi, .mkv, .webm)",
                type=["mp4", "mov", "avi", "mkv", "webm"],
                key="slam_walkthrough_video",
            )
            if vid_file is not None:
                vid_ext = vid_file.name.rsplit(".", 1)[-1].lower()
                mime = f"video/{'mp4' if vid_ext in {'mp4', 'm4v'} else vid_ext}"
                st.video(vid_file.getvalue(), format=mime)

            if st.button(
                "Start Video -> Map Build Job", type="primary", disabled=not engines[engine_choice]["available"]
            ):
                if vid_file is None:
                    st.error("Upload a walkthrough video first.")
                else:
                    try:
                        raw_bytes = vid_file.getvalue()
                        clean_name = validate_video_upload(vid_file.name, raw_bytes, max_mb=CONFIG.max_video_upload_mb)
                        env_vid_dir = VIDEOS_DIR / env_id
                        env_vid_dir.mkdir(parents=True, exist_ok=True)
                        saved_vid = safe_resolve_under(env_vid_dir, f"{int(time.time())}_{clean_name}")
                        saved_vid.write_bytes(raw_bytes)
                        cap_meta = cv2.VideoCapture(str(saved_vid))
                        v_fps = float(cap_meta.get(cv2.CAP_PROP_FPS) or 0.0)
                        v_fcnt = float(cap_meta.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
                        v_w = int(cap_meta.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                        v_h = int(cap_meta.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                        cap_meta.release()
                        vid_rec = storage.record_walkthrough_video(
                            environment_id=env_id,
                            filename=clean_name,
                            file_path=saved_vid,
                            size_mb=len(raw_bytes) / (1024.0 * 1024.0),
                            duration_s=(v_fcnt / v_fps) if v_fps > 0 else 0.0,
                            width=v_w,
                            height=v_h,
                            fps=v_fps,
                            status="processing",
                            actor_role=actor_role,
                        )
                        patterns = [line.strip() for line in pat_text.splitlines() if line.strip()]
                        storage.update_environment(env_id, ocr_patterns=patterns, actor_role=actor_role)

                        def _task(progress_cb, cancel_ev):
                            try:
                                out = run_video_to_map_pipeline(
                                    storage=storage,
                                    environment_id=env_id,
                                    video_path=saved_vid,
                                    floor=floor_name,
                                    engine=engine_choice,
                                    camera_id=cam_id,
                                    aruco_dict=None if aruco_dict == "None" else aruco_dict,
                                    aruco_marker_size_m=float(aruco_size) if aruco_size > 0 else None,
                                    run_ocr=run_ocr,
                                    run_door_detection=run_doors,
                                    ocr_patterns=patterns,
                                    actor_role=actor_role,
                                    progress_cb=progress_cb,
                                    cancel_event=cancel_ev,
                                )
                                storage.update_walkthrough_video_status(
                                    vid_rec["video_id"], "completed", actor_role=actor_role
                                )
                                return out
                            except Exception:
                                storage.update_walkthrough_video_status(
                                    vid_rec["video_id"], "failed", actor_role=actor_role
                                )
                                raise

                        jid = jobs.submit(f"Build SLAM Map ({floor_name})", _task)
                        st.session_state["active_slam_job_id"] = jid
                        st.success(f"Started background job `{jid}`.")
                    except (UploadValidationError, PermissionDeniedError, ValueError) as exc:
                        st.error(str(exc))

        with c_jobs:
            st.markdown("#### Background Mapping Jobs")
            job_list = jobs.list_jobs()
            if not job_list:
                st.info("No mapping jobs launched in this session yet.")
            for job in job_list[:4]:
                st.markdown(f"**{job['title']}** (`{job['job_id']}`) — `{job['status']}` ({job['elapsed_s']}s)")
                st.progress(float(job["progress"]), text=job["message"])
                if job["status"] in {"queued", "running"}:
                    b_ref, b_can = st.columns(2)
                    if b_ref.button("Refresh Status", key=f"ref_{job['job_id']}"):
                        st.rerun()
                    if b_can.button("Cancel Job", key=f"can_{job['job_id']}"):
                        jobs.cancel(job["job_id"])
                        st.rerun()
                elif job["status"] == "completed" and job["result"]:
                    res = job["result"]
                    st.success(
                        f"Keyframes: {res['keyframes']} · 3D Pts: {res['points3d']} · "
                        f"Auto Nodes: {res['nodes_created']} · OCR Signs: {res['ocr_detections']} · "
                        f"Doors: {res.get('door_detections', 0)}"
                    )
                    qa1, qa2 = st.columns(2)
                    if qa1.button("Open in Map Editor", key=f"ed_{job['job_id']}", width="stretch"):
                        st.session_state["active_page"] = "Interactive Map Editor"
                        st.rerun()
                    if qa2.button("Publish Map Now", key=f"pub_{job['job_id']}", type="primary", width="stretch"):
                        storage.publish_environment(env_id, True, actor_role=actor_role)
                        st.success(f"Published **{active_env['name']}** for User navigation!")
                        st.rerun()
                    if res.get("lost_segments"):
                        st.warning(
                            f"Tracking lost on {len(res['lost_segments'])} segment(s): "
                            + ", ".join(f"{s['start_s']:.1f}s-{s['end_s']:.1f}s" for s in res["lost_segments"])
                        )
                    for w in res.get("warnings", []):
                        st.caption(f"Warning: {w}")
                elif job["status"] == "failed":
                    st.error(job["error"])

        st.divider()
        st.markdown("#### Built Floor Maps")
        s_maps = storage.list_slam_maps(env_id)
        if s_maps:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Map ID": m["map_id"],
                            "Floor": m["floor"],
                            "Engine": m["engine"],
                            "Keyframes": m["metrics"].get("registered_keyframes", 0),
                            "3D Points": m["metrics"].get("num_points3d", 0),
                            "Scale Status": (
                                "metres (calibrated)" if m["is_scale_calibrated"] else "relative units (uncalibrated)"
                            ),
                            "Lost Segments": len(m["lost_segments"]),
                        }
                        for m in s_maps
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("No SLAM maps built for this environment yet.")

    # ------------------------------------------------------------------
    # Tab 3: Metric Scale Calibration & Error Check
    # ------------------------------------------------------------------
    with tabs[2]:
        s_maps = storage.list_slam_maps(env_id)
        if not s_maps:
            st.info("Build a floor map from a walkthrough video first.")
        else:
            map_by_id = {m["map_id"]: m for m in s_maps}
            sel_mid = st.selectbox(
                "Select Floor Map to Calibrate",
                list(map_by_id.keys()),
                format_func=lambda mid: f"{map_by_id[mid]['floor']} ({mid})",
                key="scale_map_sel",
            )
            m_res = storage.load_slam_map_result(sel_mid)
            st.info(
                f"Current scale factor: **{m_res.scale_factor:.4f}** · Status: "
                f"**{'metres (calibrated)' if m_res.is_scale_calibrated else 'relative units (uncalibrated)'}**"
            )

            sc1, sc2 = st.columns(2, gap="large")
            with sc1:
                st.markdown("##### Method A: Two-Point Real Distance")
                locs = [
                    loc
                    for loc in storage.list_locations(env_id)
                    if loc.get("x") is not None and loc.get("y") is not None
                ]
                if len(locs) < 2:
                    st.caption("Need at least 2 positioned nodes in this map.")
                else:
                    loc_opts = {loc["location_id"]: f"{loc['name']} ({loc['x']:.2f}, {loc['y']:.2f})" for loc in locs}
                    pt_a = st.selectbox("Point A", list(loc_opts.keys()), format_func=lambda x: loc_opts[x], key="sc_a")
                    pt_b = st.selectbox(
                        "Point B",
                        list(loc_opts.keys()),
                        index=min(1, len(locs) - 1),
                        format_func=lambda x: loc_opts[x],
                        key="sc_b",
                    )
                    real_m = st.number_input(
                        "Measured real distance (metres)", min_value=0.1, value=5.0, step=0.1, key="sc_real_m"
                    )
                    if st.button("Apply Two-Point Calibration", type="primary"):
                        try:
                            la = next(loc for loc in locs if loc["location_id"] == pt_a)
                            lb = next(loc for loc in locs if loc["location_id"] == pt_b)
                            sc_out = calibrate_scale_two_points(
                                (la["x"], la["y"], la.get("z") or 0.0),
                                (lb["x"], lb["y"], lb.get("z") or 0.0),
                                real_m,
                                current_scale=m_res.scale_factor,
                            )
                            ratio = sc_out.scale_factor / max(m_res.scale_factor, 1e-9)
                            apply_scale_to_map(m_res, sc_out.scale_factor, is_calibrated=True)
                            storage.update_slam_map_scale(
                                sel_mid, m_res, scale_method="two_point_manual", actor_role=actor_role
                            )
                            for loc in locs:
                                if loc.get("map_id") == sel_mid or not loc.get("map_id"):
                                    storage.update_location(
                                        loc["location_id"],
                                        x=float(loc["x"]) * ratio,
                                        y=float(loc["y"]) * ratio,
                                        z=(float(loc["z"]) * ratio) if loc.get("z") is not None else None,
                                        actor_role=actor_role,
                                    )
                            for edge in storage.list_connections(env_id):
                                storage.add_connection(
                                    env_id,
                                    edge["source_id"],
                                    edge["target_id"],
                                    distance=float(edge["distance"]) * ratio,
                                    connection_type=edge["connection_type"],
                                    bidirectional=edge["bidirectional"],
                                    accessible=edge["accessible"],
                                    notes=edge["notes"],
                                    connection_id=edge["connection_id"],
                                    actor_role=actor_role,
                                )
                            st.success(sc_out.message)
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

            with sc2:
                st.markdown("##### Method B: Re-run ArUco Marker Auto-Scale")
                d_name = st.selectbox("Dictionary", list(ARUCO_DICTS.keys()), key="ar_re_dict")
                m_sz = st.number_input(
                    "Marker side length (m)", min_value=0.02, max_value=2.0, value=0.20, step=0.02, key="ar_re_sz"
                )
                if st.button("Detect ArUco & Calibrate"):
                    res_ar = detect_aruco_scale(
                        m_res.keyframes, m_res.intrinsics, float(m_sz), d_name, m_res.scale_factor
                    )
                    if res_ar.success:
                        apply_scale_to_map(m_res, res_ar.scale_factor, is_calibrated=True)
                        storage.update_slam_map_scale(
                            sel_mid, m_res, scale_method=f"aruco:{d_name}", actor_role=actor_role
                        )
                        st.success(res_ar.message)
                        st.rerun()
                    else:
                        st.warning(res_ar.message)

                st.divider()
                st.markdown("##### Independent Scale Error Check")
                if len(locs) >= 2:
                    ea = st.selectbox(
                        "Check Point 1", list(loc_opts.keys()), format_func=lambda x: loc_opts[x], key="err_a"
                    )
                    eb = st.selectbox(
                        "Check Point 2",
                        list(loc_opts.keys()),
                        index=min(1, len(locs) - 1),
                        format_func=lambda x: loc_opts[x],
                        key="err_b",
                    )
                    gt_m = st.number_input(
                        "Independent measured distance (m)", min_value=0.1, value=3.0, step=0.1, key="err_gt"
                    )
                    if st.button("Compute Scale Error"):
                        la = next(loc for loc in locs if loc["location_id"] == ea)
                        lb = next(loc for loc in locs if loc["location_id"] == eb)
                        err_rep = evaluate_scale_error(
                            (float(la["x"]), float(la["y"]), 0.0), (float(lb["x"]), float(lb["y"]), 0.0), float(gt_m)
                        )
                        st.metric(
                            "Estimated Distance",
                            f"{err_rep['estimated_m']:.3f} m",
                            delta=f"{err_rep['abs_error_m']:.3f} m ({err_rep['pct_error']:.1f}%) err",
                        )

    # ------------------------------------------------------------------
    # Tab 4: OCR Review & Frame Labelling Tool
    # ------------------------------------------------------------------
    with tabs[3]:
        st.markdown("#### Room Signage OCR Review & Precision/Recall Benchmark")
        ocr_rows = storage.list_ocr_detections(env_id)
        locs = storage.list_locations(env_id)
        loc_map = {loc["location_id"]: loc["name"] for loc in locs}

        if ocr_rows:
            for row in ocr_rows:
                with st.expander(
                    f"{'✅' if row['admin_confirmed'] else '🟡'} `{row['text']}` · Conf: {row['confidence']:.0%} · Frames: {row['frame_count']}"
                ):
                    c_txt, c_node, c_btn = st.columns([1.2, 1.2, 0.8])
                    ed_txt = c_txt.text_input("Sign Text", value=row["text"], key=f"ocr_txt_{row['ocr_id']}")
                    node_keys = [""] + list(loc_map.keys())
                    curr_idx = node_keys.index(row["nearest_node_id"]) if row["nearest_node_id"] in node_keys else 0
                    ed_node = c_node.selectbox(
                        "Attached Graph Node",
                        node_keys,
                        index=curr_idx,
                        format_func=lambda nid: loc_map.get(nid, "None"),
                        key=f"ocr_node_{row['ocr_id']}",
                    )
                    if c_btn.button("Confirm Label", key=f"ocr_conf_{row['ocr_id']}", type="primary"):
                        storage.confirm_ocr_detection(row["ocr_id"], True, ed_txt, ed_node, actor_role=actor_role)
                        st.success("Confirmed!")
                        st.rerun()
        else:
            st.info("No OCR room signs stored yet. Build a map with OCR enabled or run the labelling tool below.")

        st.divider()
        st.markdown("#### Keyframe OCR Labelling & Evaluation Tool")
        s_maps = storage.list_slam_maps(env_id)
        if s_maps:
            lbl_mid = st.selectbox("Map keyframes to label", [m["map_id"] for m in s_maps], key="lbl_map_sel")
            m_res = storage.load_slam_map_result(lbl_mid)
            if m_res.keyframes:
                kf_idx = st.slider("Keyframe", 0, len(m_res.keyframes) - 1, 0, key="lbl_kf_slider")
                kf = m_res.keyframes[kf_idx]
                bgr = cv2.imread(kf.image_path, cv2.IMREAD_COLOR)
                if bgr is not None:
                    st.image(
                        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                        caption=f"{kf.keyframe_id} ({kf.timestamp_s:.1f}s)",
                        width=460,
                    )
                gt_labels = st.session_state.setdefault("ocr_gt_labels", {})
                curr_val = ", ".join(gt_labels.get(kf.keyframe_id, []))
                typed = st.text_input(
                    "Ground-truth room signs in this frame (comma-separated)",
                    value=curr_val,
                    key=f"gt_in_{kf.keyframe_id}",
                )
                if st.button("Save Frame Ground Truth"):
                    gt_labels[kf.keyframe_id] = [t.strip() for t in typed.split(",") if t.strip()]
                    st.success(f"Saved {len(gt_labels[kf.keyframe_id])} label(s) for {kf.keyframe_id}.")

                if gt_labels and st.button("Evaluate OCR Precision / Recall on Labelled Frames"):
                    try:
                        backend = get_ocr_backend("auto")
                        preds: dict[str, list[str]] = {}
                        for fid in gt_labels:
                            match_kf = next((k for k in m_res.keyframes if k.keyframe_id == fid), None)
                            if match_kf is None:
                                continue
                            kbgr = cv2.imread(match_kf.image_path, cv2.IMREAD_COLOR)
                            if kbgr is None:
                                continue
                            boxes = backend.detect(cv2.cvtColor(kbgr, cv2.COLOR_BGR2RGB))
                            preds[fid] = [
                                b.normalized_text
                                for b in boxes
                                if b.confidence >= 0.40 and matches_room_patterns(b.normalized_text)
                            ]
                        rep = evaluate_ocr_predictions(preds, gt_labels)
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Precision", f"{rep['precision']:.1%}")
                        m2.metric("Recall", f"{rep['recall']:.1%}")
                        m3.metric("F1 Score", f"{rep['f1']:.1%}")
                    except Exception as exc:
                        st.error(str(exc))

    # ------------------------------------------------------------------
    # Tab 5: Multi-Floor Links
    # ------------------------------------------------------------------
    with tabs[4]:
        st.markdown("#### Connect Floors via Stairs / Elevators / Escalators")
        s_maps = storage.list_slam_maps(env_id)
        locs = storage.list_locations(env_id)
        if len(locs) < 2:
            st.info("Need nodes on multiple floors to create vertical links.")
        else:
            loc_labels = {loc["location_id"]: f"{loc['name']} [Floor {loc['floor']}]" for loc in locs}
            l_ids = list(loc_labels.keys())
            f1, f2 = st.columns(2)
            src_node = f1.selectbox("From Node (Floor A)", l_ids, format_func=lambda x: loc_labels[x], key="fl_src")
            dst_node = f2.selectbox(
                "To Node (Floor B)",
                l_ids,
                index=min(1, len(l_ids) - 1),
                format_func=lambda x: loc_labels[x],
                key="fl_dst",
            )
            f3, f4, f5 = st.columns(3)
            ctype = f3.selectbox("Transition Type", ["stairs", "elevator", "escalator", "ramp"], key="fl_type")
            dist_m = f4.number_input("Vertical travel distance (m)", min_value=0.5, value=4.5, step=0.5, key="fl_dist")
            acc = f5.checkbox("Wheelchair Accessible", value=(ctype != "stairs"), key="fl_acc")
            if st.button("Create Multi-Floor Link", type="primary"):
                if src_node == dst_node:
                    st.error("Select two different nodes.")
                else:
                    src_l = storage.get_location(src_node)
                    dst_l = storage.get_location(dst_node)
                    storage.add_floor_link(
                        env_id,
                        src_l.get("map_id", "") if src_l else "",
                        src_node,
                        dst_l.get("map_id", "") if dst_l else "",
                        dst_node,
                        connection_type=ctype,
                        distance_m=float(dist_m),
                        accessible=acc,
                        actor_role=actor_role,
                    )
                    st.success("Multi-floor link saved.")
                    st.rerun()

            links = storage.list_floor_links(env_id)
            if links:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "From": loc_labels.get(lnk["source_node_id"], lnk["source_node_id"]),
                                "To": loc_labels.get(lnk["target_node_id"], lnk["target_node_id"]),
                                "Type": lnk["connection_type"],
                                "Distance": lnk["distance_m"],
                                "Accessible": lnk["accessible"],
                            }
                            for lnk in links
                        ]
                    ),
                    hide_index=True,
                    width="stretch",
                )
