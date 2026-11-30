"""Shared settings and model identifiers for the navigation demo."""
from dataclasses import dataclass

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
        "person", "car", "bicycle", "motorcycle", "bus", "truck", "chair",
        "table", "bench", "dog", "wall", "building", "vegetation", "tree",
    )

CONFIG = AppConfig()

