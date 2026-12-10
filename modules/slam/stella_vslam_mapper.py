"""Optional Stella-VSLAM WSL2 subprocess adapter behind BaseMapper."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import threading

import numpy as np

from modules.calibration import CameraIntrinsics
from modules.slam.base import BaseMapper, MapResult, PoseResult, ProgressCallback


class StellaVSLAMMapper(BaseMapper):
    """Adapter for running Stella-VSLAM inside WSL2 Ubuntu (optional real-time SLAM)."""

    engine_name = "stella_vslam"

    def __init__(
        self,
        wsl_distro: str = "Ubuntu",
        binary_path: str = "/opt/stella_vslam/build/run_video_slam",
        vocab_path: str = "/opt/stella_vslam/orb_vocab.fbow",
    ) -> None:
        self.wsl_distro = wsl_distro
        self.binary_path = binary_path
        self.vocab_path = vocab_path

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        if shutil.which("wsl") is None:
            return False, "WSL2 not installed on this Windows host."
        try:
            proc = subprocess.run(
                ["wsl", "-d", "Ubuntu", "-e", "test", "-x", "/opt/stella_vslam/build/run_video_slam"],
                capture_output=True,
                timeout=4,
            )
            if proc.returncode == 0:
                return True, "Stella-VSLAM WSL2 binary detected."
            return (
                False,
                "Stella-VSLAM not built in WSL2 (/opt/stella_vslam/build/run_video_slam missing); use pycolmap.",
            )
        except Exception as exc:
            return False, f"WSL2 Stella-VSLAM check failed: {exc}"

    @staticmethod
    def _win_to_wsl_path(path: Path) -> str:
        resolved = path.resolve()
        drive = resolved.drive.rstrip(":").lower()
        rest = resolved.as_posix().split(":", 1)[-1]
        return f"/mnt/{drive}{rest}"

    def build_map(
        self,
        video_path: str | Path,
        work_dir: str | Path,
        intrinsics: CameraIntrinsics | None = None,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        extracted_frames: list[tuple[int, float, np.ndarray]] | None = None,
    ) -> MapResult:
        available, reason = self.is_available()
        if not available:
            raise RuntimeError(f"Stella-VSLAM unavailable: {reason}")
        raise RuntimeError(
            "Stella-VSLAM WSL2 binary detected, but automated config/msg export requires completing the WSL2 build setup script in docs."
        )

    def localize(
        self,
        frame_rgb: np.ndarray,
        map_result: MapResult,
        intrinsics: CameraIntrinsics | None = None,
    ) -> PoseResult:
        available, reason = self.is_available()
        return PoseResult(
            localized=False,
            position_xyz=None,
            heading_deg=None,
            confidence=0.0,
            inliers=0,
            good_matches=0,
            reason=f"Stella-VSLAM localization unavailable: {reason}",
        )
