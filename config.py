"""Shared settings, constants, and model identifiers for the indoor navigation system."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "navigation.db"
IMAGES_DIR = DATA_DIR / "images"
FEATURES_DIR = DATA_DIR / "features"
MAPS_DIR = DATA_DIR / "maps"
VIDEOS_DIR = DATA_DIR / "videos"
CALIB_DIR = DATA_DIR / "calibration"
BACKUPS_DIR = DATA_DIR / "backups"

BUILDING_TYPES: tuple[str, ...] = (
    "Shopping Mall",
    "Hospital",
    "Airport",
    "Railway Station",
    "College / University",
    "Office Building",
    "Hotel",
    "Museum",
    "Warehouse",
    "Other Indoor Building",
)

LOCATION_CATEGORIES: tuple[str, ...] = (
    "Room",
    "Corridor",
    "Junction",
    "Entrance / Exit",
    "Lobby / Atrium",
    "Elevator",
    "Stairs",
    "Escalator",
    "Restroom",
    "Desk / Counter",
    "Gate / Platform",
    "Ward / Clinic",
    "Shop / Store",
    "Exhibit",
    "Storage / Bay",
    "Other",
)

CONNECTION_TYPES: tuple[str, ...] = (
    "corridor",
    "door",
    "junction",
    "hallway",
    "stairs",
    "elevator",
    "escalator",
    "ramp",
    "walkway",
)


@dataclass(frozen=True)
class AppConfig:
    yolo_model: str = "yolo11n.pt"
    segmentation_model: str = "nvidia/segformer-b0-finetuned-ade-512-512"
    depth_model: str = "depth-anything/Depth-Anything-V2-Small-hf"
    default_confidence: float = 0.35
    grid_rows: int = 36
    grid_cols: int = 48
    walkable_terms: tuple[str, ...] = ("road", "sidewalk", "floor", "path")
    obstacle_terms: tuple[str, ...] = (
        "person",
        "car",
        "bicycle",
        "motorcycle",
        "bus",
        "truck",
        "chair",
        "table",
        "bench",
        "dog",
        "wall",
        "building",
        "vegetation",
        "tree",
    )
    # Visual localization defaults
    orb_max_features: int = 1000
    orb_max_image_dim: int = 800
    lowe_ratio: float = 0.75
    min_good_matches: int = 12
    localization_confidence_threshold: float = 0.35
    min_margin_over_second: float = 0.05
    min_blur_variance: float = 25.0
    min_brightness: float = 25.0
    max_brightness: float = 235.0
    min_contrast_std: float = 12.0
    # Video mapping, SLAM, OCR & security defaults
    slam_max_image_dim: int = 960
    slam_min_blur_variance: float = 30.0
    slam_min_motion_px: float = 18.0
    slam_max_keyframes: int = 180
    max_image_upload_mb: int = 25
    max_video_upload_mb: int = 500
    max_point_cloud_vis_points: int = 15000
    default_room_patterns: tuple[str, ...] = (
        r"\b(?:[A-Z]{1,4}[-\s]?)?\d{2,4}[A-Z]?\b",
        r"\b(?:ROOM|RM|LAB|HALL|WARD|GATE|EXIT|SUITE|OFFICE|CLASS)\s*[-#:]?\s*[A-Z0-9]{1,8}\b",
    )


CONFIG = AppConfig()
