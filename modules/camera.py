from __future__ import annotations

import base64
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np
from PIL import Image


def image_from_bytes(data: bytes) -> np.ndarray:
    """Decode uploaded image bytes as RGB; reject corrupt and unsupported files."""
    try:
        return np.asarray(Image.open(BytesIO(data)).convert("RGB"))
    except Exception as exc:
        raise ValueError(f"Could not read that image: {exc}") from exc


def sample_video_bytes(data: bytes, suffix: str = ".mp4", max_frames: int = 120):
    """Read a bounded, evenly spaced set of frames as (seconds, BGR image)."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Install OpenCV to process video files.") from exc
    suffix = suffix or ".mp4"
    if not suffix.startswith("."):
        suffix = "." + suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
        temp.write(data)
        filename = temp.name
    cap = cv2.VideoCapture(filename)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not fps or not total:
            raise ValueError("The video has no readable frames or frame-rate metadata.")
        count = min(max_frames, total)
        indices = np.linspace(0, total - 1, count, dtype=int)
        samples = []
        for index in np.unique(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if ok and frame is not None:
                samples.append((float(index / fps), frame))
        if not samples:
            raise ValueError("No video frames could be decoded.")
        return samples
    finally:
        cap.release()
        Path(filename).unlink(missing_ok=True)


def decode_base64_rgb(data_url: str) -> np.ndarray:
    """Decode a base64 or data-URL JPEG/PNG string into an RGB numpy array."""
    raw_b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw_bytes = base64.b64decode(raw_b64)
    return image_from_bytes(raw_bytes)


def _open_cv2_capture(camera_index: int):
    import cv2

    if sys.platform.startswith("win"):
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            cap = cv2.VideoCapture(int(camera_index), backend)
            if cap.isOpened():
                return cap
            cap.release()
    return cv2.VideoCapture(int(camera_index))


def capture_webcam(camera_index: int = 0):
    """Capture a single RGB frame from a local OpenCV camera index."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Install OpenCV to use a webcam.") from exc
    camera = _open_cv2_capture(int(camera_index))
    try:
        if not camera.isOpened():
            raise RuntimeError(
                f"Camera {camera_index} could not be opened. Check OS permissions, ensure no other app is locking it, or try another index."
            )
        ok, frame = camera.read()
        if not ok or frame is None:
            raise RuntimeError("The camera opened but did not provide a valid frame.")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        camera.release()


class PersistentWebcamReader:
    """Keep an OpenCV VideoCapture handle open across polling frames on Windows/Linux."""

    def __init__(self, camera_index: int = 0) -> None:
        self.camera_index = int(camera_index)
        self._cap: Any = None

    def read_rgb(self, camera_index: int | None = None) -> np.ndarray:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("Install OpenCV to use a webcam.") from exc
        idx = self.camera_index if camera_index is None else int(camera_index)
        if self._cap is None or idx != self.camera_index or not self._cap.isOpened():
            self.release()
            self.camera_index = idx
            self._cap = _open_cv2_capture(idx)
        if not self._cap or not self._cap.isOpened():
            self.release()
            raise RuntimeError(
                f"Camera {idx} could not be opened. Check OS camera privacy settings, close other apps using the webcam, or try another index."
            )
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Camera {idx} opened but did not return a video frame.")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None


def webrtc_available() -> bool:
    try:
        import av  # noqa: F401
        import streamlit_webrtc  # noqa: F401

        return True
    except ImportError:
        return False


def get_webrtc_rtc_configuration() -> dict[str, Any]:
    """Return ICE server config for browser WebRTC (override via INDNAV_ICE_SERVERS_JSON)."""
    raw = os.environ.get("INDNAV_ICE_SERVERS_JSON", "").strip()
    if raw:
        try:
            servers = json.loads(raw)
            if isinstance(servers, list):
                return {"iceServers": servers}
        except Exception:
            pass
    return {"iceServers": [{"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}]}


def build_mobile_video_constraints(facing_mode: str = "environment") -> dict[str, Any]:
    """Build WebRTC media constraints preferring rear ('environment') camera on phones."""
    mode = "user" if str(facing_mode).strip().lower() == "user" else "environment"
    return {
        "video": {
            "facingMode": {"ideal": mode},
            "width": {"ideal": 640},
            "height": {"ideal": 480},
        },
        "audio": False,
    }


def render_live_webrtc(
    confidence: float = 0.35,
    camera_index: int = 0,
    enabled: bool = True,
    model_name: str = "yolo11n.pt",
    classes=None,
    facing_mode: str = "environment",
):
    """Start browser camera streaming; frames pass through YOLO when its extra is installed."""
    try:
        import av
        from streamlit_webrtc import webrtc_streamer
    except ImportError as exc:
        raise RuntimeError("Install the live-camera extras with pip install -r requirements-live.txt.") from exc

    def video_frame_callback(frame):
        import cv2

        if not enabled:
            return frame
        bgr = frame.to_ndarray(format="bgr24")
        try:
            from .detection import detect_objects
            from .visualization import draw_detections

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            result = detect_objects(rgb, confidence=confidence, classes=classes, model_name=model_name)
            rgb = draw_detections(rgb, result["detections"])
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except (RuntimeError, ImportError):
            pass
        return av.VideoFrame.from_ndarray(bgr, format="bgr24")

    return webrtc_streamer(
        key=f"navigation-camera-{camera_index}-{facing_mode}",
        video_frame_callback=video_frame_callback,
        rtc_configuration=get_webrtc_rtc_configuration(),
        media_stream_constraints=build_mobile_video_constraints(facing_mode),
        desired_playing_state=True,
        video_html_attrs={"autoPlay": True, "playsInline": True, "muted": True},
        async_processing=True,
    )
