"""Swappable SLAM / SfM mapping backends."""

from modules.slam.base import (
    BaseMapper,
    KeyframeData,
    MapResult,
    PointCloudData,
    PoseResult,
    TrackingSegment,
    load_map_artifacts,
    save_map_artifacts,
)
from modules.slam.pycolmap_mapper import PyColmapMapper, extract_motion_keyframes
from modules.slam.registry import get_mapper, list_available_engines
from modules.slam.stella_vslam_mapper import StellaVSLAMMapper

__all__ = [
    "BaseMapper",
    "KeyframeData",
    "MapResult",
    "PointCloudData",
    "PoseResult",
    "PyColmapMapper",
    "StellaVSLAMMapper",
    "TrackingSegment",
    "extract_motion_keyframes",
    "get_mapper",
    "list_available_engines",
    "load_map_artifacts",
    "save_map_artifacts",
]
