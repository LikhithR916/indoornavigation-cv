"""Registry of SLAM / SfM mapping backends."""

from __future__ import annotations

from modules.slam.base import BaseMapper
from modules.slam.pycolmap_mapper import PyColmapMapper
from modules.slam.stella_vslam_mapper import StellaVSLAMMapper

MAPPER_CLASSES: dict[str, type[BaseMapper]] = {
    "pycolmap": PyColmapMapper,
    "stella_vslam": StellaVSLAMMapper,
}


def get_mapper(engine: str = "pycolmap") -> BaseMapper:
    key = str(engine or "pycolmap").strip().lower()
    cls = MAPPER_CLASSES.get(key)
    if cls is None:
        raise ValueError(f"Unknown SLAM engine '{engine}'. Available: {', '.join(MAPPER_CLASSES)}.")
    return cls()


def list_available_engines() -> dict[str, dict[str, str | bool]]:
    status: dict[str, dict[str, str | bool]] = {}
    for name, cls in MAPPER_CLASSES.items():
        ok, msg = cls.is_available()
        status[name] = {"available": ok, "message": msg}
    return status
