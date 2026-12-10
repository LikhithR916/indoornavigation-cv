"""Upload validation, path-traversal protection, and filename sanitization."""

from __future__ import annotations

from pathlib import Path
import re

ALLOWED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm"})
ALLOWED_JSON_EXTENSIONS: frozenset[str] = frozenset({".json"})


class UploadValidationError(ValueError):
    """Raised when an uploaded file fails size, type, or path checks."""


def sanitize_filename(name: str, default: str = "upload") -> str:
    """Return a safe single-segment filename with no directory components."""
    base = Path(str(name or default)).name
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", base).strip("._")
    return cleaned or default


def safe_resolve_under(base_dir: str | Path, target: str | Path) -> Path:
    """Resolve `target` and verify it stays strictly inside `base_dir`."""
    base = Path(base_dir).resolve()
    candidate = (base / target).resolve() if not Path(target).is_absolute() else Path(target).resolve()
    if candidate != base and base not in candidate.parents:
        raise UploadValidationError(f"Path traversal blocked: '{target}' escapes '{base}'.")
    return candidate


def _has_image_magic(data: bytes) -> bool:
    if len(data) < 12:
        return False
    return (
        data.startswith(b"\xff\xd8\xff")  # JPEG
        or data.startswith(b"\x89PNG\r\n\x1a\n")  # PNG
        or data.startswith(b"BM")  # BMP
        or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")  # WEBP
    )


def _has_video_magic(data: bytes) -> bool:
    if len(data) < 12:
        return False
    if data[4:8] == b"ftyp":  # MP4 / MOV
        return True
    if data[:4] == b"RIFF" and data[8:12] == b"AVI ":  # AVI
        return True
    if data[:4] == b"\x1a\x45\xdf\xa3":  # MKV / WEBM (EBML)
        return True
    return False


def validate_image_upload(filename: str, data: bytes, max_mb: int = 25) -> str:
    """Validate uploaded image extension, size, and header magic bytes."""
    clean = sanitize_filename(filename, "image.png")
    ext = Path(clean).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise UploadValidationError(
            f"Unsupported image type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))}."
        )
    if not data:
        raise UploadValidationError("Uploaded image file is empty.")
    limit = int(max_mb) * 1024 * 1024
    if len(data) > limit:
        raise UploadValidationError(f"Image exceeds {max_mb} MB upload limit ({len(data) / (1024 * 1024):.1f} MB).")
    if not _has_image_magic(data):
        raise UploadValidationError("File content does not match a valid JPEG, PNG, BMP, or WEBP image header.")
    return clean


def validate_video_upload(filename: str, data: bytes, max_mb: int = 500) -> str:
    """Validate uploaded video extension, size, and container header."""
    clean = sanitize_filename(filename, "video.mp4")
    ext = Path(clean).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise UploadValidationError(
            f"Unsupported video type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}."
        )
    if not data:
        raise UploadValidationError("Uploaded video file is empty.")
    limit = int(max_mb) * 1024 * 1024
    if len(data) > limit:
        raise UploadValidationError(f"Video exceeds {max_mb} MB upload limit ({len(data) / (1024 * 1024):.1f} MB).")
    if not _has_video_magic(data):
        raise UploadValidationError("File content does not match a supported MP4, MOV, AVI, MKV, or WEBM container.")
    return clean
