"""pycolmap-based SfM mapper with ORB loop-closure pairing and 2D-3D PnP localization."""

from __future__ import annotations

import gc
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

from config import CONFIG
from modules.calibration import CameraIntrinsics, estimate_fallback_intrinsics
from modules.slam.base import (
    BaseMapper,
    KeyframeData,
    MapResult,
    PointCloudData,
    PoseResult,
    ProgressCallback,
    TrackingSegment,
)


def _resize_max(rgb: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if max_dim <= 0 or longest <= max_dim:
        return rgb
    scale = max_dim / float(longest)
    return cv2.resize(
        rgb,
        (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def extract_motion_keyframes(
    video_path: str | Path,
    max_dim: int = CONFIG.slam_max_image_dim,
    min_blur_variance: float = CONFIG.slam_min_blur_variance,
    min_motion_px: float = CONFIG.slam_min_motion_px,
    max_keyframes: int = CONFIG.slam_max_keyframes,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[tuple[int, float, np.ndarray]], dict[str, Any]]:
    """Sample sharp, motion-gated keyframes from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0.0 or total_frames <= 0:
            raise ValueError("Video has no readable frames or frame-rate metadata.")

        # Read at most ~4 frames per second of video to keep CPU sampling fast.
        step = max(1, int(round(fps / 4.0)))
        keyframes: list[tuple[int, float, np.ndarray]] = []
        prev_gray: np.ndarray | None = None
        prev_pts: np.ndarray | None = None
        blurry_skipped = 0
        static_skipped = 0
        sampled_frames = 0

        frame_idx = 0
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Mapping job cancelled by user.")
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue

            sampled_frames += 1
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized = _resize_max(rgb, max_dim)
            gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
            blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())

            if blur < min_blur_variance and keyframes:
                blurry_skipped += 1
                frame_idx += 1
                continue

            accept = False
            if prev_gray is None or prev_pts is None or len(prev_pts) < 12:
                accept = True
            else:
                nxt_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_pts, None)
                if nxt_pts is not None and status is not None:
                    valid = status.ravel() == 1
                    if np.sum(valid) < 12:
                        accept = True
                    else:
                        disp = np.linalg.norm(nxt_pts[valid] - prev_pts[valid], axis=2).ravel()
                        median_motion = float(np.median(disp)) if disp.size else 0.0
                        if median_motion >= min_motion_px:
                            accept = True
                        else:
                            static_skipped += 1
                else:
                    accept = True

            if accept:
                keyframes.append((frame_idx, float(frame_idx / fps), resized))
                prev_gray = gray
                prev_pts = cv2.goodFeaturesToTrack(gray, maxCorners=150, qualityLevel=0.01, minDistance=12)
                if progress_cb is not None and total_frames > 0:
                    progress_cb(min(0.2, 0.2 * (frame_idx / total_frames)), f"Selected {len(keyframes)} keyframes...")
                if len(keyframes) >= max_keyframes:
                    break

            frame_idx += 1

        if len(keyframes) < 3:
            raise ValueError(
                f"Only {len(keyframes)} usable keyframe(s) extracted from video; need at least 3 sharp frames with camera motion."
            )

        stats = {
            "fps": fps,
            "total_video_frames": total_frames,
            "sampled_frames": sampled_frames,
            "selected_keyframes": len(keyframes),
            "blurry_skipped": blurry_skipped,
            "static_skipped": static_skipped,
        }
        return keyframes, stats
    finally:
        cap.release()


def _heading_from_rotation(R_cw: np.ndarray) -> float:
    """Compute camera forward yaw angle (degrees in XY plane) from world-to-camera rotation."""
    forward_world = R_cw.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return float(math.degrees(math.atan2(forward_world[1], forward_world[0])))


def _detect_loop_pairs_orb(
    images_rgb: list[np.ndarray],
    names: list[str],
    min_index_gap: int = 8,
    max_pairs: int = 80,
) -> list[tuple[str, str]]:
    """Find candidate loop-closure pairs among non-adjacent keyframes using ORB matching."""
    orb = cv2.ORB_create(nfeatures=500)  # type: ignore[attr-defined]
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    descs: list[np.ndarray | None] = []
    for rgb in images_rgb:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        _, d = orb.detectAndCompute(gray, None)
        descs.append(d)

    scored_pairs: list[tuple[int, int, int]] = []
    n = len(images_rgb)
    for i in range(n):
        di = descs[i]
        if di is None or len(di) < 12:
            continue
        for j in range(i + min_index_gap, n):
            dj = descs[j]
            if dj is None or len(dj) < 12:
                continue
            matches = matcher.knnMatch(di, dj, k=2)
            good = sum(1 for pair in matches if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance)
            if good >= 22:
                scored_pairs.append((good, i, j))

    scored_pairs.sort(reverse=True)
    return [(names[i], names[j]) for _, i, j in scored_pairs[:max_pairs]]


class PyColmapMapper(BaseMapper):
    """Offline SfM mapper via pycolmap + real-time CPU ORB/PnP localization."""

    engine_name = "pycolmap"

    def __init__(self, orb_features: int = CONFIG.orb_max_features) -> None:
        self.orb_features = int(orb_features)
        self._orb = cv2.ORB_create(nfeatures=self.orb_features, scaleFactor=1.2, nlevels=8)  # type: ignore[attr-defined]
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        try:
            import pycolmap

            return True, f"pycolmap {pycolmap.__version__} ready (Windows native)"
        except ImportError as exc:
            return False, f"pycolmap not installed: {exc}"

    def build_map(
        self,
        video_path: str | Path,
        work_dir: str | Path,
        intrinsics: CameraIntrinsics | None = None,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        extracted_frames: list[tuple[int, float, np.ndarray]] | None = None,
    ) -> MapResult:
        import pycolmap

        started = time.perf_counter()
        work = Path(work_dir)
        images_dir = work / "sfm_images"
        sparse_dir = work / "sparse"
        db_path = work / "colmap.db"
        images_dir.mkdir(parents=True, exist_ok=True)
        sparse_dir.mkdir(parents=True, exist_ok=True)
        if db_path.exists():
            db_path.unlink()

        if extracted_frames is not None:
            keyframes_raw = [
                (int(idx), float(ts), _resize_max(rgb, CONFIG.slam_max_image_dim)) for idx, ts, rgb in extracted_frames
            ]
            sampling_stats = {"selected_keyframes": len(keyframes_raw), "source": "pre_extracted"}
        else:
            keyframes_raw, sampling_stats = extract_motion_keyframes(
                video_path,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Mapping job cancelled by user.")

        h0, w0 = keyframes_raw[0][2].shape[:2]
        warnings: list[str] = []
        if intrinsics is None:
            eff_intrinsics = estimate_fallback_intrinsics(w0, h0)
            warnings.append(eff_intrinsics.warning)
        else:
            eff_intrinsics = intrinsics.scaled(w0, h0)
            if not eff_intrinsics.is_calibrated and eff_intrinsics.warning:
                warnings.append(eff_intrinsics.warning)

        image_names: list[str] = []
        for idx, (_, _, rgb) in enumerate(keyframes_raw):
            if rgb.shape[:2] != (h0, w0):
                rgb = cv2.resize(rgb, (w0, h0), interpolation=cv2.INTER_AREA)
            fname = f"kf_{idx:05d}.png"
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(images_dir / fname), bgr)
            image_names.append(fname)

        if progress_cb:
            progress_cb(0.30, f"Extracting SIFT features on {len(image_names)} keyframes...")

        # Cap COLMAP OpenMP/thread counts to prevent multi-thread OOM crashes on ~1 GB Cloud pods.
        n_threads = max(1, min(2, int(os.environ.get("INDNAV_COLMAP_THREADS", "2"))))
        gc.collect()

        cam_model, cam_params = eff_intrinsics.to_colmap_params()
        reader_opts = pycolmap.ImageReaderOptions()  # type: ignore[attr-defined]
        reader_opts.camera_model = cam_model
        reader_opts.camera_params = cam_params

        sift_opts = pycolmap.FeatureExtractionOptions()  # type: ignore[attr-defined]
        sift_opts.max_image_size = max(w0, h0)
        sift_opts.num_threads = n_threads
        sift_opts.use_gpu = False
        if hasattr(sift_opts, "sift"):
            sift_opts.sift.max_num_features = 2048

        pycolmap.extract_features(  # type: ignore[attr-defined]
            database_path=db_path,
            image_path=images_dir,
            camera_mode=pycolmap.CameraMode.SINGLE,  # type: ignore[attr-defined]
            reader_options=reader_opts,
            extraction_options=sift_opts,
        )

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Mapping job cancelled by user.")

        if progress_cb:
            progress_cb(0.50, "Matching keyframes & loop-closure candidates...")

        match_opts = pycolmap.FeatureMatchingOptions()  # type: ignore[attr-defined]
        match_opts.num_threads = n_threads
        match_opts.use_gpu = False

        loop_pairs: list[tuple[str, str]] = []
        if len(image_names) <= 60:
            pycolmap.match_exhaustive(database_path=db_path, matching_options=match_opts)  # type: ignore[attr-defined]
        else:
            seq_opts = pycolmap.SequentialPairingOptions()  # type: ignore[attr-defined]
            seq_opts.overlap = 10
            pycolmap.match_sequential(  # type: ignore[attr-defined]
                database_path=db_path,
                matching_options=match_opts,
                pairing_options=seq_opts,
            )
            loop_pairs = _detect_loop_pairs_orb([kf[2] for kf in keyframes_raw], image_names)
            if loop_pairs:
                pairs_file = work / "loop_pairs.txt"
                pairs_file.write_text("\n".join(f"{a} {b}" for a, b in loop_pairs), encoding="utf-8")
                pair_opts = pycolmap.ImportedPairingOptions()  # type: ignore[attr-defined]
                pair_opts.match_list_path = pairs_file
                pycolmap.match_image_pairs(  # type: ignore[attr-defined]
                    database_path=db_path,
                    matching_options=match_opts,
                    pairing_options=pair_opts,
                )

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Mapping job cancelled by user.")

        if progress_cb:
            progress_cb(0.70, "Running incremental bundle adjustment...")

        gc.collect()
        inc_opts = pycolmap.IncrementalPipelineOptions()  # type: ignore[attr-defined]
        inc_opts.num_threads = n_threads

        reconstructions = pycolmap.incremental_mapping(  # type: ignore[attr-defined]
            database_path=db_path,
            image_path=images_dir,
            output_path=sparse_dir,
            options=inc_opts,
        )
        if not reconstructions:
            raise RuntimeError(
                "SfM reconstruction failed: insufficient feature overlap or motion parallax between keyframes. "
                "Try walking more slowly with better lighting."
            )

        primary = max(reconstructions.values(), key=lambda rec: rec.num_reg_images())
        if primary.num_reg_images() < 2 or primary.num_points3D() < 10:
            raise RuntimeError(
                f"Reconstruction produced too little geometry ({primary.num_reg_images()} frames, {primary.num_points3D()} 3D points)."
            )

        if progress_cb:
            progress_cb(0.88, "Indexing 3D landmarks & ORB descriptors...")

        # Compact 3D point cloud array and colmap_id -> index map
        pt3d_ids = list(primary.points3D.keys())
        pt3d_id_to_idx = {pid: idx for idx, pid in enumerate(pt3d_ids)}
        xyz = np.array([primary.points3D[pid].xyz for pid in pt3d_ids], dtype=np.float64)
        rgb_pts = np.array([primary.points3D[pid].color for pid in pt3d_ids], dtype=np.uint8)
        errors = np.array([primary.points3D[pid].error for pid in pt3d_ids], dtype=np.float32)

        reg_by_name = {img.name: img for img in primary.images.values() if img.has_pose}

        # Tracking-loss segment analysis
        tracking_segments: list[TrackingSegment] = []
        curr_status: str | None = None
        seg_start = 0
        for i in range(len(image_names)):
            st_flag = "tracked" if image_names[i] in reg_by_name else "lost"
            if curr_status is None:
                curr_status = st_flag
                seg_start = i
            elif st_flag != curr_status:
                tracking_segments.append(
                    TrackingSegment(
                        start_idx=keyframes_raw[seg_start][0],
                        end_idx=keyframes_raw[i - 1][0],
                        start_s=keyframes_raw[seg_start][1],
                        end_s=keyframes_raw[i - 1][1],
                        status=curr_status,
                        frame_count=i - seg_start,
                        reason=(
                            "Frames failed SfM registration (low texture/blur/fast turn)"
                            if curr_status == "lost"
                            else ""
                        ),
                    )
                )
                curr_status = st_flag
                seg_start = i
        if curr_status is not None:
            tracking_segments.append(
                TrackingSegment(
                    start_idx=keyframes_raw[seg_start][0],
                    end_idx=keyframes_raw[-1][0],
                    start_s=keyframes_raw[seg_start][1],
                    end_s=keyframes_raw[-1][1],
                    status=curr_status,
                    frame_count=len(image_names) - seg_start,
                    reason=(
                        "Frames failed SfM registration (low texture/blur/fast turn)" if curr_status == "lost" else ""
                    ),
                )
            )

        lost_segments = [s for s in tracking_segments if s.status == "lost"]
        if lost_segments:
            warnings.append(
                f"Tracking lost on {len(lost_segments)} segment(s) ({sum(s.frame_count for s in lost_segments)} keyframes). "
                "You can upload a supplemental video segment covering the gap."
            )

        # Build KeyframeData objects with ORB keypoints linked to COLMAP 3D points
        keyframes_out: list[KeyframeData] = []
        for i, fname in enumerate(image_names):
            col_img = reg_by_name.get(fname)
            if col_img is None:
                continue
            frame_idx, ts_s, rgb_img = keyframes_raw[i]
            pose = col_img.cam_from_world()
            R_cw = np.asarray(pose.rotation.matrix(), dtype=np.float64)
            t_cw = np.asarray(pose.translation, dtype=np.float64)
            pos_xyz = np.asarray(col_img.projection_center(), dtype=np.float64)
            heading = _heading_from_rotation(R_cw)

            gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
            gray_eq = self._clahe.apply(gray)
            kps, desc = self._orb.detectAndCompute(gray_eq, None)
            if kps and desc is not None and len(kps) > 0:
                kp_xy = np.array([kp.pt for kp in kps], dtype=np.float32)
            else:
                kp_xy = np.empty((0, 2), dtype=np.float32)
                desc = None

            kp_to_pt3d = np.full((len(kp_xy),), -1, dtype=np.int32)
            obs_xy: list[np.ndarray] = []
            obs_pt_idx: list[int] = []
            for p2d in col_img.points2D:
                if p2d.has_point3D():
                    mapped = pt3d_id_to_idx.get(p2d.point3D_id, -1)
                    if mapped >= 0:
                        obs_xy.append(np.asarray(p2d.xy, dtype=np.float32))
                        obs_pt_idx.append(mapped)

            if len(kp_xy) > 0 and obs_xy:
                tree = cKDTree(kp_xy)
                dists, nearest_kps = tree.query(np.asarray(obs_xy, dtype=np.float32), distance_upper_bound=8.0)
                for obs_i, (dist_px, kp_i) in enumerate(zip(dists, nearest_kps)):
                    if np.isfinite(dist_px) and kp_i < len(kp_to_pt3d) and kp_to_pt3d[kp_i] < 0:
                        kp_to_pt3d[kp_i] = obs_pt_idx[obs_i]

            keyframes_out.append(
                KeyframeData(
                    keyframe_id=f"kf_{i:05d}",
                    frame_idx=frame_idx,
                    timestamp_s=ts_s,
                    image_path=str(images_dir / fname),
                    width=w0,
                    height=h0,
                    rotation_cw=R_cw,
                    translation_cw=t_cw,
                    position_xyz=pos_xyz,
                    heading_deg=heading,
                    keypoints_xy=kp_xy,
                    descriptors=desc,
                    kp_to_point3d=kp_to_pt3d,
                )
            )

        elapsed = time.perf_counter() - started
        if progress_cb:
            progress_cb(1.0, f"Reconstructed {len(keyframes_out)} keyframes & {len(xyz)} 3D points.")

        return MapResult(
            engine=self.engine_name,
            keyframes=keyframes_out,
            point_cloud=PointCloudData(xyz=xyz, rgb=rgb_pts, errors=errors),
            intrinsics=eff_intrinsics,
            scale_factor=1.0,
            is_scale_calibrated=False,
            tracking_segments=tracking_segments,
            warnings=warnings,
            metrics={
                "elapsed_s": round(elapsed, 2),
                "registered_keyframes": len(keyframes_out),
                "total_candidate_keyframes": len(image_names),
                "num_points3d": int(len(xyz)),
                "loop_closure_pairs": len(loop_pairs),
                "mean_reprojection_error_px": round(float(np.mean(errors)), 3) if errors.size else 0.0,
                **sampling_stats,
            },
        )

    def localize(
        self,
        frame_rgb: np.ndarray,
        map_result: MapResult,
        intrinsics: CameraIntrinsics | None = None,
        top_k: int = 5,
        min_inliers: int = 10,
    ) -> PoseResult:
        """Retrieve top-k keyframes by ORB matching and solve 6-DoF pose via PnP + RANSAC."""
        if not map_result.keyframes or len(map_result.point_cloud.xyz) == 0:
            return PoseResult(
                localized=False,
                position_xyz=None,
                heading_deg=None,
                confidence=0.0,
                inliers=0,
                good_matches=0,
                reason="Map has no reconstructed keyframes or 3D landmarks.",
            )

        ref_w, ref_h = map_result.keyframes[0].width, map_result.keyframes[0].height
        resized = (
            cv2.resize(frame_rgb, (ref_w, ref_h), interpolation=cv2.INTER_AREA)
            if frame_rgb.shape[:2] != (ref_h, ref_w)
            else frame_rgb
        )
        gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY) if resized.ndim == 3 else resized
        gray_eq = self._clahe.apply(gray)
        kps, q_desc = self._orb.detectAndCompute(gray_eq, None)
        if not kps or q_desc is None or len(kps) < 8:
            return PoseResult(
                localized=False,
                position_xyz=None,
                heading_deg=None,
                confidence=0.0,
                inliers=0,
                good_matches=0,
                reason="Insufficient ORB keypoints in query frame.",
            )
        q_xy = np.array([kp.pt for kp in kps], dtype=np.float32)

        # Stage 1: Image retrieval across map keyframes
        retrieval: list[tuple[int, int, int, list[cv2.DMatch]]] = []
        for idx, kf in enumerate(map_result.keyframes):
            if kf.descriptors is None or len(kf.descriptors) < 6:
                continue
            raw = self._matcher.knnMatch(q_desc, kf.descriptors, k=2)
            good = [m for pair in raw if len(pair) == 2 and (m := pair[0]).distance < 0.75 * pair[1].distance]
            linked = sum(1 for m in good if m.trainIdx < len(kf.kp_to_point3d) and kf.kp_to_point3d[m.trainIdx] >= 0)
            if good:
                retrieval.append((linked, len(good), idx, good))

        if not retrieval:
            return PoseResult(
                localized=False,
                position_xyz=None,
                heading_deg=None,
                confidence=0.0,
                inliers=0,
                good_matches=0,
                reason="No ORB descriptor matches found against map keyframes.",
            )

        retrieval.sort(key=lambda item: (item[0], item[1]), reverse=True)
        top_candidates = retrieval[: max(1, top_k)]
        best_linked, best_good, best_kf_idx, _ = top_candidates[0]

        # Stage 2: Aggregate unique 2D-3D correspondences across top-k keyframes
        pts_2d: list[np.ndarray] = []
        pts_3d: list[np.ndarray] = []
        seen_q_idx: set[int] = set()
        for _, _, kf_idx, good_matches in top_candidates:
            kf = map_result.keyframes[kf_idx]
            for m in sorted(good_matches, key=lambda mm: mm.distance):
                if m.queryIdx in seen_q_idx:
                    continue
                if m.trainIdx < len(kf.kp_to_point3d):
                    pt3d_idx = int(kf.kp_to_point3d[m.trainIdx])
                    if 0 <= pt3d_idx < len(map_result.point_cloud.xyz):
                        seen_q_idx.add(m.queryIdx)
                        pts_2d.append(q_xy[m.queryIdx])
                        pts_3d.append(map_result.point_cloud.xyz[pt3d_idx])

        cand_summary = [
            {
                "keyframe_id": map_result.keyframes[kf_idx].keyframe_id,
                "node_id": map_result.keyframes[kf_idx].node_id,
                "good_matches": good_cnt,
                "linked_3d_matches": linked_cnt,
            }
            for linked_cnt, good_cnt, kf_idx, _ in top_candidates
        ]

        if len(pts_2d) < max(6, min_inliers):
            return PoseResult(
                localized=False,
                position_xyz=None,
                heading_deg=None,
                confidence=min(0.3, len(pts_2d) / 25.0),
                inliers=0,
                good_matches=best_good,
                matched_keyframe_id=map_result.keyframes[best_kf_idx].keyframe_id,
                nearest_node_id=map_result.keyframes[best_kf_idx].node_id or None,
                reason=f"Too few 2D-3D landmark matches ({len(pts_2d)} < {max(6, min_inliers)} required).",
                candidates=cand_summary,
            )

        eff_intr = (intrinsics or map_result.intrinsics).scaled(ref_w, ref_h)
        K = eff_intr.camera_matrix()
        dist = eff_intr.dist_array()

        ok, rvec, tvec, inliers_idx = cv2.solvePnPRansac(
            np.asarray(pts_3d, dtype=np.float64),
            np.asarray(pts_2d, dtype=np.float64),
            K,
            dist,
            iterationsCount=200,
            reprojectionError=6.0,
            confidence=0.99,
            flags=cv2.SOLVEPNP_EPNP,
        )
        inlier_count = int(len(inliers_idx)) if ok and inliers_idx is not None else 0
        if not ok or inlier_count < min_inliers:
            return PoseResult(
                localized=False,
                position_xyz=None,
                heading_deg=None,
                confidence=round(min(0.34, inlier_count / max(min_inliers * 2.0, 1.0)), 3),
                inliers=inlier_count,
                good_matches=best_good,
                matched_keyframe_id=map_result.keyframes[best_kf_idx].keyframe_id,
                nearest_node_id=map_result.keyframes[best_kf_idx].node_id or None,
                reason=f"Geometric PnP RANSAC verification failed ({inlier_count} inliers < {min_inliers} required).",
                candidates=cand_summary,
            )

        R_cw, _ = cv2.Rodrigues(rvec)
        pos_xyz = (-R_cw.T @ tvec.ravel()).astype(np.float64)
        heading_deg = _heading_from_rotation(R_cw)

        # Compute reprojection error over inliers
        proj, _ = cv2.projectPoints(np.asarray(pts_3d, dtype=np.float64)[inliers_idx.ravel()], rvec, tvec, K, dist)
        reproj_err = float(
            np.mean(
                np.linalg.norm(proj.reshape(-1, 2) - np.asarray(pts_2d, dtype=np.float64)[inliers_idx.ravel()], axis=1)
            )
        )

        inlier_score = min(1.0, inlier_count / 30.0)
        match_score = min(1.0, best_good / 45.0)
        reproj_score = max(0.0, min(1.0, 1.0 - reproj_err / 8.0))
        conf = float(np.clip(0.55 * inlier_score + 0.25 * match_score + 0.20 * reproj_score, 0.0, 1.0))

        best_kf = map_result.keyframes[best_kf_idx]
        return PoseResult(
            localized=True,
            position_xyz=pos_xyz,
            heading_deg=heading_deg,
            confidence=round(conf, 4),
            inliers=inlier_count,
            good_matches=best_good,
            matched_keyframe_id=best_kf.keyframe_id,
            nearest_node_id=best_kf.node_id or None,
            reason=f"6-DoF PnP localized near {best_kf.keyframe_id} ({inlier_count} RANSAC inliers, {reproj_err:.2f} px err).",
            candidates=cand_summary,
            reprojection_error_px=round(reproj_err, 3),
        )
