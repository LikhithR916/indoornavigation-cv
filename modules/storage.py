"""Persistent SQLite and filesystem storage for indoor environments, maps, and reference images."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import io
import json
import logging
from pathlib import Path
import re
import shutil
import sqlite3
from typing import Any
import uuid
import zipfile

import cv2
import numpy as np

from config import BACKUPS_DIR, CALIB_DIR, DB_PATH, FEATURES_DIR, IMAGES_DIR, MAPS_DIR
from modules.auth import VALID_ROLES, hash_password, require_role, verify_password
from modules.calibration import CameraIntrinsics
from modules.indoor_map import IndoorMap
from modules.migrations import apply_migrations
from modules.security import safe_resolve_under
from modules.slam.base import MapResult, load_map_artifacts, save_map_artifacts

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS environments (
    environment_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    building_type TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS locations (
    location_id TEXT PRIMARY KEY,
    environment_id TEXT NOT NULL,
    name TEXT NOT NULL,
    floor TEXT NOT NULL DEFAULT 'Ground',
    category TEXT NOT NULL DEFAULT 'Room',
    description TEXT NOT NULL DEFAULT '',
    x REAL,
    y REAL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (environment_id) REFERENCES environments(environment_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS reference_images (
    image_id TEXT PRIMARY KEY,
    location_id TEXT NOT NULL,
    environment_id TEXT NOT NULL,
    file_path TEXT NOT NULL,
    descriptor_path TEXT NOT NULL DEFAULT '',
    angle_label TEXT NOT NULL DEFAULT 'Front',
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    quality_score REAL NOT NULL DEFAULT 0.0,
    keypoint_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (location_id) REFERENCES locations(location_id) ON DELETE CASCADE,
    FOREIGN KEY (environment_id) REFERENCES environments(environment_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS connections (
    connection_id TEXT PRIMARY KEY,
    environment_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    distance REAL NOT NULL,
    connection_type TEXT NOT NULL DEFAULT 'corridor',
    bidirectional INTEGER NOT NULL DEFAULT 1,
    accessible INTEGER NOT NULL DEFAULT 1,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (environment_id) REFERENCES environments(environment_id) ON DELETE CASCADE,
    FOREIGN KEY (source_id) REFERENCES locations(location_id) ON DELETE CASCADE,
    FOREIGN KEY (target_id) REFERENCES locations(location_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS navigation_history (
    history_id TEXT PRIMARY KEY,
    environment_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    source_id TEXT NOT NULL DEFAULT '',
    destination_id TEXT NOT NULL DEFAULT '',
    predicted_location_id TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT '',
    details TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (environment_id) REFERENCES environments(environment_id) ON DELETE CASCADE
);
"""


class StorageError(RuntimeError):
    """Raised when persistent storage cannot be initialized or accessed safely."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _slugify(text: str, prefix: str = "item") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    short_uid = uuid.uuid4().hex[:6]
    base = cleaned[:28] if cleaned else prefix
    return f"{base}_{short_uid}"


class StorageManager:
    """Manages SQLite persistence, reference image files, and map import/export."""

    def __init__(
        self,
        db_path: str | Path = DB_PATH,
        images_dir: str | Path = IMAGES_DIR,
        features_dir: str | Path = FEATURES_DIR,
        maps_dir: str | Path = MAPS_DIR,
        calib_dir: str | Path = CALIB_DIR,
        backups_dir: str | Path = BACKUPS_DIR,
        default_actor_role: str = "admin",
    ) -> None:
        self.db_path = Path(db_path)
        self.images_dir = Path(images_dir)
        self.features_dir = Path(features_dir)
        self.maps_dir = Path(maps_dir)
        self.calib_dir = Path(calib_dir)
        self.backups_dir = Path(backups_dir)
        self.default_actor_role = default_actor_role
        self._init_storage()

    def _check_admin(self, actor_role: str | None) -> None:
        require_role(self.default_actor_role if actor_role is None else actor_role, "admin")

    def _init_storage(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.features_dir.mkdir(parents=True, exist_ok=True)
        self.maps_dir.mkdir(parents=True, exist_ok=True)
        self.calib_dir.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        try:
            with self._connect() as conn:
                conn.executescript(SCHEMA_SQL)
                apply_migrations(conn)
        except sqlite3.DatabaseError as exc:
            # Back up a corrupted database file so the app can recover cleanly.
            backup_path = self.db_path.with_suffix(f".corrupt.{uuid.uuid4().hex[:6]}.db")
            try:
                if self.db_path.exists():
                    shutil.move(str(self.db_path), str(backup_path))
                with self._connect() as conn:
                    conn.executescript(SCHEMA_SQL)
                    apply_migrations(conn)
                logger.warning("Recovered from corrupted DB; moved old DB to %s", backup_path)
            except Exception as inner_exc:
                raise StorageError(f"Failed to initialize storage at {self.db_path}: {inner_exc}") from exc

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Environments
    # ------------------------------------------------------------------
    def create_environment(
        self,
        name: str,
        building_type: str = "Other Indoor Building",
        description: str = "",
        environment_id: str | None = None,
        is_published: bool = False,
        actor_role: str | None = None,
    ) -> dict[str, Any]:
        self._check_admin(actor_role)
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Environment name cannot be empty.")
        env_id = (environment_id or _slugify(clean_name, "env")).strip()
        now = _utc_now()
        pub_at = now if is_published else ""
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO environments (
                        environment_id, name, building_type, description,
                        is_published, published_at, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        env_id,
                        clean_name,
                        building_type.strip() or "Other Indoor Building",
                        description.strip(),
                        1 if is_published else 0,
                        pub_at,
                        now,
                        now,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Environment ID already exists: {env_id}") from exc
        return self.get_environment(env_id)  # type: ignore[return-value]

    def list_environments(self, published_only: bool = False) -> list[dict[str, Any]]:
        query = "SELECT * FROM environments"
        if published_only:
            query += " WHERE COALESCE(is_published, 0) = 1"
        query += " ORDER BY updated_at DESC, name ASC"
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["is_published"] = bool(d.get("is_published", 0))
            out.append(d)
        return out

    def get_environment(self, environment_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM environments WHERE environment_id = ?",
                (environment_id,),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["is_published"] = bool(d.get("is_published", 0))
        return d

    def update_environment(
        self,
        environment_id: str,
        name: str | None = None,
        building_type: str | None = None,
        description: str | None = None,
        ocr_patterns: list[str] | None = None,
        is_published: bool | None = None,
        actor_role: str | None = None,
    ) -> dict[str, Any]:
        self._check_admin(actor_role)
        existing = self.get_environment(environment_id)
        if existing is None:
            raise ValueError(f"Environment not found: {environment_id}")
        new_name = existing["name"] if name is None else name.strip()
        if not new_name:
            raise ValueError("Environment name cannot be empty.")
        new_type = (
            existing["building_type"] if building_type is None else (building_type.strip() or existing["building_type"])
        )
        new_desc = existing["description"] if description is None else description.strip()
        new_pats = (
            existing.get("ocr_patterns_json", "")
            if ocr_patterns is None
            else json.dumps([str(p) for p in ocr_patterns if str(p).strip()])
        )
        pub_flag = bool(existing.get("is_published", False)) if is_published is None else bool(is_published)
        pub_at = existing.get("published_at", "")
        if is_published is True and not pub_at:
            pub_at = _utc_now()
        elif is_published is False:
            pub_at = ""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE environments
                SET name = ?, building_type = ?, description = ?, ocr_patterns_json = ?,
                    is_published = ?, published_at = ?, updated_at = ?
                WHERE environment_id = ?
                """,
                (
                    new_name,
                    new_type,
                    new_desc,
                    new_pats,
                    1 if pub_flag else 0,
                    pub_at,
                    _utc_now(),
                    environment_id,
                ),
            )
        return self.get_environment(environment_id)  # type: ignore[return-value]

    def publish_environment(
        self,
        environment_id: str,
        published: bool = True,
        actor_role: str | None = None,
    ) -> dict[str, Any]:
        """Publish or unpublish an indoor map environment for User navigation."""
        return self.update_environment(environment_id, is_published=published, actor_role=actor_role)

    def delete_environment(self, environment_id: str, actor_role: str | None = None) -> bool:
        self._check_admin(actor_role)
        map_dirs = [Path(m["map_dir"]) for m in self.list_slam_maps(environment_id)]
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM environments WHERE environment_id = ?",
                (environment_id,),
            )
        if cursor.rowcount == 0:
            return False
        shutil.rmtree(self.images_dir / environment_id, ignore_errors=True)
        shutil.rmtree(self.features_dir / environment_id, ignore_errors=True)
        for mdir in map_dirs:
            shutil.rmtree(mdir, ignore_errors=True)
        return True

    def get_environment_summary(self, environment_id: str) -> dict[str, int]:
        with self._connect() as conn:
            loc_count = conn.execute(
                "SELECT COUNT(*) FROM locations WHERE environment_id = ?", (environment_id,)
            ).fetchone()[0]
            img_count = conn.execute(
                "SELECT COUNT(*) FROM reference_images WHERE environment_id = ?", (environment_id,)
            ).fetchone()[0]
            conn_count = conn.execute(
                "SELECT COUNT(*) FROM connections WHERE environment_id = ?", (environment_id,)
            ).fetchone()[0]
        return {"locations": int(loc_count), "images": int(img_count), "connections": int(conn_count)}

    # ------------------------------------------------------------------
    # Locations
    # ------------------------------------------------------------------
    def add_location(
        self,
        environment_id: str,
        name: str,
        floor: str = "Ground",
        category: str = "Room",
        description: str = "",
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        location_id: str | None = None,
        map_id: str = "",
        node_source: str = "manual",
        confirmed: bool = True,
        qr_code: str = "",
        actor_role: str | None = None,
    ) -> dict[str, Any]:
        self._check_admin(actor_role)
        if self.get_environment(environment_id) is None:
            raise ValueError(f"Environment not found: {environment_id}")
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Location name cannot be empty.")
        loc_id = (location_id or _slugify(clean_name, "loc")).strip()
        now = _utc_now()
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO locations (
                        location_id, environment_id, name, floor, category, description,
                        x, y, z, map_id, node_source, confirmed, qr_code, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        loc_id,
                        environment_id,
                        clean_name,
                        floor.strip() or "Ground",
                        category.strip() or "Room",
                        description.strip(),
                        float(x) if x is not None else None,
                        float(y) if y is not None else None,
                        float(z) if z is not None else None,
                        str(map_id or ""),
                        str(node_source or "manual"),
                        1 if confirmed else 0,
                        str(qr_code or "").strip(),
                        now,
                    ),
                )
                conn.execute(
                    "UPDATE environments SET updated_at = ? WHERE environment_id = ?",
                    (now, environment_id),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Location ID already exists: {loc_id}") from exc
        return self.get_location(loc_id)  # type: ignore[return-value]

    def list_locations(self, environment_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM locations WHERE environment_id = ? ORDER BY floor ASC, name ASC",
                (environment_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_location(self, location_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM locations WHERE location_id = ?",
                (location_id,),
            ).fetchone()
        return dict(row) if row else None

    def update_location(
        self,
        location_id: str,
        name: str | None = None,
        floor: str | None = None,
        category: str | None = None,
        description: str | None = None,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        clear_coords: bool = False,
        confirmed: bool | None = None,
        qr_code: str | None = None,
        actor_role: str | None = None,
    ) -> dict[str, Any]:
        self._check_admin(actor_role)
        existing = self.get_location(location_id)
        if existing is None:
            raise ValueError(f"Location not found: {location_id}")
        new_name = existing["name"] if name is None else name.strip()
        if not new_name:
            raise ValueError("Location name cannot be empty.")
        new_x = None if clear_coords else (existing["x"] if x is None else float(x))
        new_y = None if clear_coords else (existing["y"] if y is None else float(y))
        new_z = None if clear_coords else (existing.get("z") if z is None else float(z))
        new_conf = int(existing.get("confirmed", 1)) if confirmed is None else (1 if confirmed else 0)
        new_qr = existing.get("qr_code", "") if qr_code is None else qr_code.strip()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE locations
                SET name = ?, floor = ?, category = ?, description = ?, x = ?, y = ?, z = ?, confirmed = ?, qr_code = ?
                WHERE location_id = ?
                """,
                (
                    new_name,
                    existing["floor"] if floor is None else (floor.strip() or "Ground"),
                    existing["category"] if category is None else (category.strip() or "Room"),
                    existing["description"] if description is None else description.strip(),
                    new_x,
                    new_y,
                    new_z,
                    new_conf,
                    new_qr,
                    location_id,
                ),
            )
            conn.execute(
                "UPDATE environments SET updated_at = ? WHERE environment_id = ?",
                (_utc_now(), existing["environment_id"]),
            )
        return self.get_location(location_id)  # type: ignore[return-value]

    def delete_location(self, location_id: str, actor_role: str | None = None) -> bool:
        self._check_admin(actor_role)
        existing = self.get_location(location_id)
        if existing is None:
            return False
        images = self.list_reference_images(location_id=location_id)
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM locations WHERE location_id = ?", (location_id,))
            conn.execute(
                "UPDATE environments SET updated_at = ? WHERE environment_id = ?",
                (_utc_now(), existing["environment_id"]),
            )
        if cursor.rowcount == 0:
            return False
        for img in images:
            self._remove_image_files(img["file_path"], img.get("descriptor_path", ""))
        loc_img_dir = self.images_dir / existing["environment_id"] / location_id
        shutil.rmtree(loc_img_dir, ignore_errors=True)
        return True

    # ------------------------------------------------------------------
    # Reference Images & Feature Cache
    # ------------------------------------------------------------------
    def add_reference_image(
        self,
        location_id: str,
        image_rgb: np.ndarray,
        angle_label: str = "Front",
        quality_score: float = 0.0,
        keypoint_count: int = 0,
        descriptors: np.ndarray | None = None,
        keypoints_xy: np.ndarray | None = None,
    ) -> dict[str, Any]:
        location = self.get_location(location_id)
        if location is None:
            raise ValueError(f"Location not found: {location_id}")
        if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[0] < 16 or image_rgb.shape[1] < 16:
            raise ValueError("Reference image must be a valid RGB image at least 16x16 pixels.")

        env_id = location["environment_id"]
        image_id = f"img_{uuid.uuid4().hex[:10]}"
        img_dir = self.images_dir / env_id / location_id
        feat_dir = self.features_dir / env_id
        img_dir.mkdir(parents=True, exist_ok=True)
        feat_dir.mkdir(parents=True, exist_ok=True)

        file_path = img_dir / f"{image_id}.png"
        bgr = cv2.cvtColor(np.asarray(image_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        ok = cv2.imwrite(str(file_path), bgr)
        if not ok:
            raise StorageError(f"Could not write reference image to {file_path}")

        descriptor_path = ""
        if descriptors is not None and len(descriptors) > 0:
            desc_file = feat_dir / f"{image_id}.npz"
            pts = keypoints_xy if keypoints_xy is not None else np.empty((0, 2), dtype=np.float32)
            np.savez_compressed(desc_file, descriptors=descriptors, keypoints_xy=pts)
            descriptor_path = str(desc_file)

        h, w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO reference_images (
                    image_id, location_id, environment_id, file_path, descriptor_path,
                    angle_label, width, height, quality_score, keypoint_count, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    image_id,
                    location_id,
                    env_id,
                    str(file_path),
                    descriptor_path,
                    angle_label.strip() or "Front",
                    w,
                    h,
                    float(quality_score),
                    int(keypoint_count),
                    now,
                ),
            )
            conn.execute(
                "UPDATE environments SET updated_at = ? WHERE environment_id = ?",
                (now, env_id),
            )
        return self.get_reference_image(image_id)  # type: ignore[return-value]

    def get_reference_image(self, image_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM reference_images WHERE image_id = ?",
                (image_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_reference_images(
        self,
        environment_id: str | None = None,
        location_id: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM reference_images"
        clauses: list[str] = []
        params: list[Any] = []
        if environment_id is not None:
            clauses.append("environment_id = ?")
            params.append(environment_id)
        if location_id is not None:
            clauses.append("location_id = ?")
            params.append(location_id)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def update_reference_image_features(
        self,
        image_id: str,
        quality_score: float,
        keypoint_count: int,
        descriptors: np.ndarray | None,
        keypoints_xy: np.ndarray | None = None,
    ) -> None:
        record = self.get_reference_image(image_id)
        if record is None:
            return
        descriptor_path = record.get("descriptor_path", "")
        if descriptors is not None and len(descriptors) > 0:
            feat_dir = self.features_dir / record["environment_id"]
            feat_dir.mkdir(parents=True, exist_ok=True)
            desc_file = feat_dir / f"{image_id}.npz"
            pts = keypoints_xy if keypoints_xy is not None else np.empty((0, 2), dtype=np.float32)
            np.savez_compressed(desc_file, descriptors=descriptors, keypoints_xy=pts)
            descriptor_path = str(desc_file)
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE reference_images
                SET descriptor_path = ?, quality_score = ?, keypoint_count = ?
                WHERE image_id = ?
                """,
                (descriptor_path, float(quality_score), int(keypoint_count), image_id),
            )

    def delete_reference_image(self, image_id: str) -> bool:
        record = self.get_reference_image(image_id)
        if record is None:
            return False
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM reference_images WHERE image_id = ?", (image_id,))
        if cursor.rowcount == 0:
            return False
        self._remove_image_files(record["file_path"], record.get("descriptor_path", ""))
        return True

    def load_image_rgb(self, file_path: str) -> np.ndarray | None:
        path = Path(file_path)
        if not path.exists():
            return None
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def load_cached_features(self, descriptor_path: str) -> tuple[np.ndarray | None, np.ndarray | None]:
        if not descriptor_path:
            return None, None
        path = Path(descriptor_path)
        if not path.exists():
            return None, None
        try:
            with np.load(path, allow_pickle=False) as data:
                descriptors = data["descriptors"]
                keypoints_xy = data["keypoints_xy"] if "keypoints_xy" in data else None
                return descriptors, keypoints_xy
        except Exception as exc:
            logger.warning("Corrupted feature cache %s ignored: %s", path, exc)
            return None, None

    @staticmethod
    def _remove_image_files(file_path: str, descriptor_path: str) -> None:
        for raw in (file_path, descriptor_path):
            if raw:
                try:
                    Path(raw).unlink(missing_ok=True)
                except OSError:
                    pass

    # ------------------------------------------------------------------
    # Connections
    # ------------------------------------------------------------------
    def add_connection(
        self,
        environment_id: str,
        source_id: str,
        target_id: str,
        distance: float = 1.0,
        connection_type: str = "corridor",
        bidirectional: bool = True,
        accessible: bool = True,
        notes: str = "",
        connection_id: str | None = None,
        node_source: str = "manual",
        confirmed: bool = True,
        disabled: bool = False,
        actor_role: str | None = None,
    ) -> dict[str, Any]:
        self._check_admin(actor_role)
        if source_id == target_id:
            raise ValueError("Source and target locations must be different.")
        if distance <= 0:
            raise ValueError("Distance must be greater than zero.")
        src = self.get_location(source_id)
        dst = self.get_location(target_id)
        if src is None or dst is None:
            raise ValueError("Both source and target locations must exist.")
        if src["environment_id"] != environment_id or dst["environment_id"] != environment_id:
            raise ValueError("Both locations must belong to the selected environment.")

        # Update existing connection if same pair already exists in this environment
        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT connection_id FROM connections
                WHERE environment_id = ?
                  AND ((source_id = ? AND target_id = ?) OR (? = 1 AND source_id = ? AND target_id = ?))
                """,
                (environment_id, source_id, target_id, 1 if bidirectional else 0, target_id, source_id),
            ).fetchone()
            now = _utc_now()
            if existing:
                conn_id = existing["connection_id"]
                conn.execute(
                    """
                    UPDATE connections
                    SET source_id = ?, target_id = ?, distance = ?, connection_type = ?,
                        bidirectional = ?, accessible = ?, notes = ?, node_source = ?, confirmed = ?, disabled = ?
                    WHERE connection_id = ?
                    """,
                    (
                        source_id,
                        target_id,
                        float(distance),
                        connection_type.strip() or "corridor",
                        1 if bidirectional else 0,
                        1 if accessible else 0,
                        notes.strip(),
                        str(node_source or "manual"),
                        1 if confirmed else 0,
                        1 if disabled else 0,
                        conn_id,
                    ),
                )
            else:
                conn_id = (connection_id or f"conn_{uuid.uuid4().hex[:10]}").strip()
                conn.execute(
                    """
                    INSERT INTO connections (
                        connection_id, environment_id, source_id, target_id, distance,
                        connection_type, bidirectional, accessible, notes, node_source, confirmed, disabled, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        conn_id,
                        environment_id,
                        source_id,
                        target_id,
                        float(distance),
                        connection_type.strip() or "corridor",
                        1 if bidirectional else 0,
                        1 if accessible else 0,
                        notes.strip(),
                        str(node_source or "manual"),
                        1 if confirmed else 0,
                        1 if disabled else 0,
                        now,
                    ),
                )
            conn.execute(
                "UPDATE environments SET updated_at = ? WHERE environment_id = ?",
                (now, environment_id),
            )
        return self.get_connection(conn_id)  # type: ignore[return-value]

    def get_connection(self, connection_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM connections WHERE connection_id = ?",
                (connection_id,),
            ).fetchone()
        if not row:
            return None
        record = dict(row)
        record["bidirectional"] = bool(record["bidirectional"])
        record["accessible"] = bool(record["accessible"])
        return record

    def list_connections(self, environment_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM connections WHERE environment_id = ? ORDER BY created_at ASC",
                (environment_id,),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["bidirectional"] = bool(item["bidirectional"])
            item["accessible"] = bool(item["accessible"])
            result.append(item)
        return result

    def delete_connection(self, connection_id: str, actor_role: str | None = None) -> bool:
        self._check_admin(actor_role)
        existing = self.get_connection(connection_id)
        if existing is None:
            return False
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM connections WHERE connection_id = ?", (connection_id,))
            conn.execute(
                "UPDATE environments SET updated_at = ? WHERE environment_id = ?",
                (_utc_now(), existing["environment_id"]),
            )
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Navigation History
    # ------------------------------------------------------------------
    def record_history(
        self,
        environment_id: str,
        event_type: str,
        source_id: str = "",
        destination_id: str = "",
        predicted_location_id: str = "",
        confidence: float = 0.0,
        status: str = "",
        details: str = "",
    ) -> dict[str, Any]:
        if self.get_environment(environment_id) is None:
            raise ValueError(f"Environment not found: {environment_id}")
        history_id = f"hist_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO navigation_history (
                    history_id, environment_id, timestamp, event_type, source_id,
                    destination_id, predicted_location_id, confidence, status, details
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    history_id,
                    environment_id,
                    now,
                    event_type,
                    source_id,
                    destination_id,
                    predicted_location_id,
                    float(confidence),
                    status,
                    details,
                ),
            )
        return {
            "history_id": history_id,
            "environment_id": environment_id,
            "timestamp": now,
            "event_type": event_type,
            "source_id": source_id,
            "destination_id": destination_id,
            "predicted_location_id": predicted_location_id,
            "confidence": float(confidence),
            "status": status,
            "details": details,
        }

    def list_history(self, environment_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        query = "SELECT * FROM navigation_history"
        params: list[Any] = []
        if environment_id is not None:
            query += " WHERE environment_id = ?"
            params.append(environment_id)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def clear_history(self, environment_id: str | None = None) -> int:
        with self._connect() as conn:
            if environment_id is None:
                cursor = conn.execute("DELETE FROM navigation_history")
            else:
                cursor = conn.execute("DELETE FROM navigation_history WHERE environment_id = ?", (environment_id,))
        return int(cursor.rowcount)

    # ------------------------------------------------------------------
    # Graph Assembly & JSON Map Import / Export
    # ------------------------------------------------------------------
    def load_indoor_map(self, environment_id: str) -> IndoorMap:
        env = self.get_environment(environment_id)
        if env is None:
            raise ValueError(f"Environment not found: {environment_id}")
        slam_maps = self.list_slam_maps(environment_id)
        any_calibrated = any(bool(m.get("is_scale_calibrated")) for m in slam_maps)
        scale_factor = float(slam_maps[0]["scale_factor"]) if slam_maps else 1.0
        indoor_map = IndoorMap(
            name=env["name"],
            building_type=env["building_type"],
            environment_id=env["environment_id"],
            is_scale_calibrated=any_calibrated,
            scale_factor=scale_factor,
        )
        images_by_loc: dict[str, list[dict[str, Any]]] = {}
        for img in self.list_reference_images(environment_id=environment_id):
            images_by_loc.setdefault(img["location_id"], []).append(img)

        for loc in self.list_locations(environment_id):
            loc_imgs = images_by_loc.get(loc["location_id"], [])
            indoor_map.add_location(
                location_id=loc["location_id"],
                name=loc["name"],
                image_path=loc_imgs[0]["file_path"] if loc_imgs else None,
                floor=loc["floor"],
                category=loc["category"],
                description=loc["description"],
                x=loc["x"],
                y=loc["y"],
                z=loc.get("z"),
                reference_images=loc_imgs,
                node_source=loc.get("node_source", "manual"),
                confirmed=bool(loc.get("confirmed", 1)),
                map_id=loc.get("map_id", ""),
                qr_code=loc.get("qr_code", ""),
            )

        for edge in self.list_connections(environment_id):
            if edge["source_id"] in indoor_map.locations and edge["target_id"] in indoor_map.locations:
                indoor_map.connect(
                    location_a=edge["source_id"],
                    location_b=edge["target_id"],
                    distance=edge["distance"],
                    connection_type=edge["connection_type"],
                    bidirectional=edge["bidirectional"],
                    accessible=edge["accessible"],
                    notes=edge["notes"],
                    disabled=bool(edge.get("disabled", 0)),
                    node_source=edge.get("node_source", "manual"),
                    confirmed=bool(edge.get("confirmed", 1)),
                )
        return indoor_map

    def export_environment_json(self, environment_id: str) -> str:
        env = self.get_environment(environment_id)
        if env is None:
            raise ValueError(f"Environment not found: {environment_id}")
        payload = {
            "schema_version": 1,
            "environment": env,
            "locations": self.list_locations(environment_id),
            "connections": self.list_connections(environment_id),
            "reference_images": [
                {
                    "image_id": img["image_id"],
                    "location_id": img["location_id"],
                    "angle_label": img["angle_label"],
                    "file_path": img["file_path"],
                    "width": img["width"],
                    "height": img["height"],
                    "quality_score": img["quality_score"],
                    "keypoint_count": img["keypoint_count"],
                }
                for img in self.list_reference_images(environment_id=environment_id)
            ],
        }
        return json.dumps(payload, indent=2)

    def import_environment_json(
        self,
        json_text: str,
        new_name: str | None = None,
        actor_role: str | None = None,
    ) -> dict[str, Any]:
        self._check_admin(actor_role)
        try:
            data = json.loads(json_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON map file: {exc}") from exc

        if not isinstance(data, dict) or "locations" not in data or "connections" not in data:
            raise ValueError("Map JSON must contain 'locations' and 'connections' lists.")

        env_meta = data.get("environment") or {}
        env_name = (new_name or env_meta.get("name") or "Imported Indoor Map").strip()
        building_type = str(env_meta.get("building_type") or "Other Indoor Building")
        description = str(env_meta.get("description") or "")

        created_env = self.create_environment(
            name=env_name,
            building_type=building_type,
            description=description,
            is_published=bool(env_meta.get("is_published", False)),
            actor_role=actor_role,
        )
        env_id = created_env["environment_id"]
        id_map: dict[str, str] = {}

        try:
            for item in data["locations"]:
                old_id = str(item.get("location_id") or item.get("id") or "")
                loc_name = str(item.get("name") or "").strip()
                if not loc_name:
                    raise ValueError("Every imported location must have a non-empty 'name'.")
                created_loc = self.add_location(
                    environment_id=env_id,
                    name=loc_name,
                    floor=str(item.get("floor") or "Ground"),
                    category=str(item.get("category") or "Room"),
                    description=str(item.get("description") or ""),
                    x=item.get("x"),
                    y=item.get("y"),
                    z=item.get("z"),
                    qr_code=str(item.get("qr_code") or ""),
                    actor_role=actor_role,
                )
                if old_id:
                    id_map[old_id] = created_loc["location_id"]
                id_map[loc_name] = created_loc["location_id"]

            for edge in data["connections"]:
                raw_src = str(edge.get("source_id") or edge.get("source") or "")
                raw_dst = str(edge.get("target_id") or edge.get("target") or "")
                src_id = id_map.get(raw_src)
                dst_id = id_map.get(raw_dst)
                if not src_id or not dst_id or src_id == dst_id:
                    continue
                self.add_connection(
                    environment_id=env_id,
                    source_id=src_id,
                    target_id=dst_id,
                    distance=float(edge.get("distance", 1.0)),
                    connection_type=str(edge.get("connection_type") or "corridor"),
                    bidirectional=bool(edge.get("bidirectional", True)),
                    accessible=bool(edge.get("accessible", True)),
                    notes=str(edge.get("notes") or ""),
                    actor_role=actor_role,
                )
        except Exception:
            self.delete_environment(env_id, actor_role=actor_role)
            raise

        return created_env

    # ------------------------------------------------------------------
    # Users & Role-Based Authentication
    # ------------------------------------------------------------------
    def has_any_users(self) -> bool:
        with self._connect() as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        return int(cnt) > 0

    def create_user(
        self,
        username: str,
        password: str,
        role: str = "user",
        actor_role: str | None = None,
    ) -> dict[str, Any]:
        clean_user = username.strip()
        if not clean_user or len(clean_user) < 2:
            raise ValueError("Username must be at least 2 characters.")
        clean_role = role.strip().lower()
        if clean_role not in VALID_ROLES:
            raise ValueError(f"Role must be one of {sorted(VALID_ROLES)}.")
        if self.has_any_users():
            self._check_admin(actor_role)
        user_id = f"usr_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        pw_hash = hash_password(password)
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO users (user_id, username, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
                    (user_id, clean_user, pw_hash, clean_role, now),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Username '{clean_user}' already exists.") from exc
        return {"user_id": user_id, "username": clean_user, "role": clean_role, "created_at": now}

    def register_standard_user(self, username: str, password: str) -> dict[str, Any]:
        """Self-registration entrypoint strictly restricted to the non-admin 'user' role."""
        clean_user = username.strip()
        if not clean_user or len(clean_user) < 2:
            raise ValueError("Username must be at least 2 characters.")
        user_id = f"usr_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        pw_hash = hash_password(password)
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO users (user_id, username, password_hash, role, created_at) VALUES (?, ?, ?, 'user', ?)",
                    (user_id, clean_user, pw_hash, now),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Username '{clean_user}' already exists.") from exc
        return {"user_id": user_id, "username": clean_user, "role": "user", "created_at": now}

    def authenticate_user(self, username: str, password: str) -> dict[str, Any] | None:
        clean_user = username.strip()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, username, password_hash, role, created_at FROM users WHERE username = ?",
                (clean_user,),
            ).fetchone()
        if not row or not verify_password(password, row["password_hash"]):
            return None
        return {
            "user_id": row["user_id"],
            "username": row["username"],
            "role": row["role"],
            "created_at": row["created_at"],
        }

    def list_users(self, actor_role: str | None = None) -> list[dict[str, Any]]:
        self._check_admin(actor_role)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT user_id, username, role, created_at FROM users ORDER BY created_at ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Camera Intrinsics Profiles
    # ------------------------------------------------------------------
    def save_camera_profile(
        self,
        intrinsics: CameraIntrinsics,
        actor_role: str | None = None,
    ) -> CameraIntrinsics:
        self._check_admin(actor_role)
        cam_id = intrinsics.camera_id or _slugify(intrinsics.name, "cam")
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO camera_profiles (
                    camera_id, name, width, height, fx, fy, cx, cy,
                    dist_coeffs_json, reprojection_error, is_calibrated, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cam_id,
                    intrinsics.name,
                    int(intrinsics.width),
                    int(intrinsics.height),
                    float(intrinsics.fx),
                    float(intrinsics.fy),
                    float(intrinsics.cx),
                    float(intrinsics.cy),
                    json.dumps([float(v) for v in intrinsics.dist_coeffs]),
                    float(intrinsics.reprojection_error) if intrinsics.reprojection_error is not None else None,
                    1 if intrinsics.is_calibrated else 0,
                    now,
                ),
            )
        intrinsics.camera_id = cam_id
        return intrinsics

    def list_camera_profiles(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM camera_profiles ORDER BY created_at DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["dist_coeffs"] = json.loads(d.pop("dist_coeffs_json", "[]"))
            d["is_calibrated"] = bool(d["is_calibrated"])
            out.append(d)
        return out

    def get_camera_profile(self, camera_id: str) -> CameraIntrinsics | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM camera_profiles WHERE camera_id = ?", (camera_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["dist_coeffs"] = json.loads(d.pop("dist_coeffs_json", "[]"))
        d["is_calibrated"] = bool(d["is_calibrated"])
        return CameraIntrinsics.from_dict(d)

    # ------------------------------------------------------------------
    # SLAM Maps, Keyframes & Auto-Graph Persistence
    # ------------------------------------------------------------------
    def save_slam_map(
        self,
        environment_id: str,
        floor: str,
        map_result: MapResult,
        camera_id: str = "",
        scale_method: str = "uncalibrated",
        map_id: str | None = None,
        actor_role: str | None = None,
    ) -> dict[str, Any]:
        self._check_admin(actor_role)
        if self.get_environment(environment_id) is None:
            raise ValueError(f"Environment not found: {environment_id}")
        mid = map_id or _slugify(f"{environment_id}_{floor}", "map")
        map_dir = safe_resolve_under(self.maps_dir, mid)
        save_map_artifacts(map_result, map_dir)
        now = _utc_now()
        lost_json = json.dumps([s.to_dict() for s in map_result.tracking_segments if s.status == "lost"])
        metrics_json = json.dumps(map_result.metrics)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO slam_maps (
                    map_id, environment_id, floor, engine, camera_id, map_dir, status,
                    scale_factor, is_scale_calibrated, scale_method, scale_error_m,
                    lost_segments_json, metrics_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'ready', ?, ?, ?, NULL, ?, ?, ?, ?)
                """,
                (
                    mid,
                    environment_id,
                    floor.strip() or "Ground",
                    map_result.engine,
                    camera_id,
                    str(map_dir),
                    float(map_result.scale_factor),
                    1 if map_result.is_scale_calibrated else 0,
                    scale_method,
                    lost_json,
                    metrics_json,
                    now,
                    now,
                ),
            )
            conn.execute("DELETE FROM slam_keyframes WHERE map_id = ?", (mid,))
            for kf in map_result.keyframes:
                conn.execute(
                    """
                    INSERT INTO slam_keyframes (
                        keyframe_id, map_id, frame_idx, timestamp_s, image_path,
                        position_xyz_json, heading_deg, orb_kp_count, node_id
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        kf.keyframe_id,
                        mid,
                        int(kf.frame_idx),
                        float(kf.timestamp_s),
                        kf.image_path,
                        json.dumps([float(v) for v in kf.position_xyz]),
                        float(kf.heading_deg),
                        int(len(kf.keypoints_xy)),
                        kf.node_id,
                    ),
                )
            conn.execute("UPDATE environments SET updated_at = ? WHERE environment_id = ?", (now, environment_id))
        return self.get_slam_map(mid)  # type: ignore[return-value]

    def list_slam_maps(self, environment_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM slam_maps WHERE environment_id = ? ORDER BY updated_at DESC",
                (environment_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["is_scale_calibrated"] = bool(d["is_scale_calibrated"])
            d["lost_segments"] = json.loads(d.pop("lost_segments_json", "[]"))
            d["metrics"] = json.loads(d.pop("metrics_json", "{}"))
            out.append(d)
        return out

    def get_slam_map(self, map_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM slam_maps WHERE map_id = ?", (map_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["is_scale_calibrated"] = bool(d["is_scale_calibrated"])
        d["lost_segments"] = json.loads(d.pop("lost_segments_json", "[]"))
        d["metrics"] = json.loads(d.pop("metrics_json", "{}"))
        return d

    def load_slam_map_result(self, map_id: str) -> MapResult:
        meta = self.get_slam_map(map_id)
        if meta is None:
            raise ValueError(f"SLAM map not found: {map_id}")
        return load_map_artifacts(meta["map_dir"])

    def update_slam_map_scale(
        self,
        map_id: str,
        map_result: MapResult,
        scale_method: str,
        scale_error_m: float | None = None,
        actor_role: str | None = None,
    ) -> dict[str, Any]:
        self._check_admin(actor_role)
        meta = self.get_slam_map(map_id)
        if meta is None:
            raise ValueError(f"SLAM map not found: {map_id}")
        save_map_artifacts(map_result, meta["map_dir"])
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE slam_maps
                SET scale_factor = ?, is_scale_calibrated = ?, scale_method = ?, scale_error_m = ?, updated_at = ?
                WHERE map_id = ?
                """,
                (
                    float(map_result.scale_factor),
                    1 if map_result.is_scale_calibrated else 0,
                    scale_method,
                    float(scale_error_m) if scale_error_m is not None else None,
                    now,
                    map_id,
                ),
            )
            # Also update auto-generated location coordinates and edge weights from scaled map
            for kf in map_result.keyframes:
                conn.execute(
                    "UPDATE slam_keyframes SET position_xyz_json = ? WHERE map_id = ? AND keyframe_id = ?",
                    (json.dumps([float(v) for v in kf.position_xyz]), map_id, kf.keyframe_id),
                )
        return self.get_slam_map(map_id)  # type: ignore[return-value]

    def save_auto_graph(
        self,
        environment_id: str,
        map_id: str,
        graph_data: dict[str, Any],
        replace_auto: bool = True,
        actor_role: str | None = None,
    ) -> dict[str, str]:
        self._check_admin(actor_role)
        if replace_auto:
            with self._connect() as conn:
                conn.execute(
                    "DELETE FROM connections WHERE environment_id = ? AND node_source = 'auto' AND confirmed = 0",
                    (environment_id,),
                )
                conn.execute(
                    "DELETE FROM locations WHERE environment_id = ? AND map_id = ? AND node_source = 'auto' AND confirmed = 0",
                    (environment_id, map_id),
                )

        id_map: dict[str, str] = {}
        for loc in graph_data.get("locations", []):
            created = self.add_location(
                environment_id=environment_id,
                name=loc["name"],
                floor=loc.get("floor", "Ground"),
                category=loc.get("category", "Room"),
                description=loc.get("description", ""),
                x=loc.get("x"),
                y=loc.get("y"),
                z=loc.get("z"),
                map_id=map_id,
                node_source="auto",
                confirmed=bool(loc.get("confirmed", False)),
                actor_role=actor_role,
            )
            id_map[loc["location_id"]] = created["location_id"]

        for edge in graph_data.get("connections", []):
            src = id_map.get(edge["source_id"], edge["source_id"])
            dst = id_map.get(edge["target_id"], edge["target_id"])
            if src == dst:
                continue
            self.add_connection(
                environment_id=environment_id,
                source_id=src,
                target_id=dst,
                distance=float(edge["distance"]),
                connection_type=edge.get("connection_type", "corridor"),
                bidirectional=bool(edge.get("bidirectional", True)),
                accessible=bool(edge.get("accessible", True)),
                notes=edge.get("notes", ""),
                node_source="auto",
                confirmed=bool(edge.get("confirmed", False)),
                actor_role=actor_role,
            )

        kf_map = graph_data.get("keyframe_node_map", {})
        if kf_map:
            with self._connect() as conn:
                for kf_id, raw_nid in kf_map.items():
                    mapped_nid = id_map.get(raw_nid, raw_nid)
                    conn.execute(
                        "UPDATE slam_keyframes SET node_id = ? WHERE map_id = ? AND keyframe_id = ?",
                        (mapped_nid, map_id, kf_id),
                    )
        return id_map

    def merge_locations(
        self,
        environment_id: str,
        remove_location_id: str,
        keep_location_id: str,
        actor_role: str | None = None,
    ) -> bool:
        self._check_admin(actor_role)
        if remove_location_id == keep_location_id:
            raise ValueError("Cannot merge a location into itself.")
        rem = self.get_location(remove_location_id)
        keep = self.get_location(keep_location_id)
        if rem is None or keep is None:
            raise ValueError("Both locations must exist to merge.")
        if rem["environment_id"] != environment_id or keep["environment_id"] != environment_id:
            raise ValueError("Both locations must belong to the same environment.")

        with self._connect() as conn:
            conns = conn.execute(
                "SELECT * FROM connections WHERE environment_id = ? AND (source_id = ? OR target_id = ?)",
                (environment_id, remove_location_id, remove_location_id),
            ).fetchall()
            for c in conns:
                new_src = keep_location_id if c["source_id"] == remove_location_id else c["source_id"]
                new_dst = keep_location_id if c["target_id"] == remove_location_id else c["target_id"]
                conn.execute("DELETE FROM connections WHERE connection_id = ?", (c["connection_id"],))
                if new_src != new_dst:
                    self.add_connection(
                        environment_id=environment_id,
                        source_id=new_src,
                        target_id=new_dst,
                        distance=float(c["distance"]),
                        connection_type=c["connection_type"],
                        bidirectional=bool(c["bidirectional"]),
                        accessible=bool(c["accessible"]),
                        notes=c["notes"],
                        actor_role=actor_role,
                    )
            conn.execute(
                "UPDATE reference_images SET location_id = ? WHERE location_id = ?",
                (keep_location_id, remove_location_id),
            )
            conn.execute(
                "UPDATE ocr_detections SET nearest_node_id = ? WHERE nearest_node_id = ?",
                (keep_location_id, remove_location_id),
            )
            conn.execute(
                "UPDATE slam_keyframes SET node_id = ? WHERE node_id = ?",
                (keep_location_id, remove_location_id),
            )
            conn.execute("DELETE FROM locations WHERE location_id = ?", (remove_location_id,))
        return True

    def toggle_connection_disabled(
        self,
        connection_id: str,
        disabled: bool,
        actor_role: str | None = None,
    ) -> None:
        self._check_admin(actor_role)
        with self._connect() as conn:
            conn.execute(
                "UPDATE connections SET disabled = ? WHERE connection_id = ?",
                (1 if disabled else 0, connection_id),
            )

    # ------------------------------------------------------------------
    # OCR Signage Detections & Floor Links
    # ------------------------------------------------------------------
    def save_ocr_detections(
        self,
        map_id: str,
        environment_id: str,
        detections: list[dict[str, Any]],
        node_id_map: dict[str, str] | None = None,
        actor_role: str | None = None,
    ) -> list[dict[str, Any]]:
        self._check_admin(actor_role)
        now = _utc_now()
        with self._connect() as conn:
            conn.execute("DELETE FROM ocr_detections WHERE map_id = ? AND admin_confirmed = 0", (map_id,))
            for det in detections:
                ocr_id = f"ocr_{uuid.uuid4().hex[:10]}"
                raw_nid = str(det.get("nearest_node_id", ""))
                mapped_nid = (node_id_map or {}).get(raw_nid, raw_nid)
                conn.execute(
                    """
                    INSERT INTO ocr_detections (
                        ocr_id, map_id, environment_id, text, normalized_text,
                        confidence, frame_count, source_keyframes_json,
                        position_xyz_json, nearest_node_id, admin_confirmed, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ocr_id,
                        map_id,
                        environment_id,
                        str(det.get("text", "")),
                        str(det.get("normalized_text", "")),
                        float(det.get("confidence", 0.0)),
                        int(det.get("frame_count", 1)),
                        json.dumps(det.get("source_keyframes", [])),
                        json.dumps(det.get("position_xyz", [0.0, 0.0, 0.0])),
                        mapped_nid,
                        1 if det.get("admin_confirmed", False) else 0,
                        now,
                    ),
                )
        return self.list_ocr_detections(environment_id, map_id=map_id)

    def list_ocr_detections(
        self,
        environment_id: str,
        map_id: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM ocr_detections WHERE environment_id = ?"
        params: list[Any] = [environment_id]
        if map_id is not None:
            query += " AND map_id = ?"
            params.append(map_id)
        query += " ORDER BY frame_count DESC, confidence DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["source_keyframes"] = json.loads(d.pop("source_keyframes_json", "[]"))
            d["position_xyz"] = json.loads(d.pop("position_xyz_json", "[0,0,0]"))
            d["admin_confirmed"] = bool(d["admin_confirmed"])
            out.append(d)
        return out

    def confirm_ocr_detection(
        self,
        ocr_id: str,
        confirmed: bool = True,
        edited_text: str | None = None,
        nearest_node_id: str | None = None,
        actor_role: str | None = None,
    ) -> None:
        self._check_admin(actor_role)
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM ocr_detections WHERE ocr_id = ?", (ocr_id,)).fetchone()
            if row is None:
                raise ValueError(f"OCR detection not found: {ocr_id}")
            new_text = row["text"] if edited_text is None else edited_text.strip()
            new_norm = new_text.upper()
            new_node = row["nearest_node_id"] if nearest_node_id is None else nearest_node_id
            conn.execute(
                """
                UPDATE ocr_detections
                SET text = ?, normalized_text = ?, nearest_node_id = ?, admin_confirmed = ?
                WHERE ocr_id = ?
                """,
                (new_text, new_norm, new_node, 1 if confirmed else 0, ocr_id),
            )
            if confirmed and new_node:
                conn.execute(
                    "UPDATE locations SET name = ?, confirmed = 1 WHERE location_id = ?",
                    (new_text, new_node),
                )

    def add_floor_link(
        self,
        environment_id: str,
        source_map_id: str,
        source_node_id: str,
        target_map_id: str,
        target_node_id: str,
        connection_type: str = "stairs",
        distance_m: float = 4.0,
        accessible: bool = False,
        actor_role: str | None = None,
    ) -> dict[str, Any]:
        self._check_admin(actor_role)
        link_id = f"lnk_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO floor_links (
                    link_id, environment_id, source_map_id, source_node_id,
                    target_map_id, target_node_id, connection_type, distance_m, accessible, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    link_id,
                    environment_id,
                    source_map_id,
                    source_node_id,
                    target_map_id,
                    target_node_id,
                    connection_type,
                    float(distance_m),
                    1 if accessible else 0,
                    now,
                ),
            )
        self.add_connection(
            environment_id=environment_id,
            source_id=source_node_id,
            target_id=target_node_id,
            distance=float(distance_m),
            connection_type=connection_type,
            bidirectional=True,
            accessible=accessible,
            notes="Multi-floor link",
            confirmed=True,
            actor_role=actor_role,
        )
        return {"link_id": link_id, "connection_type": connection_type, "distance_m": float(distance_m)}

    def list_floor_links(self, environment_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM floor_links WHERE environment_id = ? ORDER BY created_at DESC",
                (environment_id,),
            ).fetchall()
        return [{**dict(r), "accessible": bool(r["accessible"])} for r in rows]

    # ------------------------------------------------------------------
    # Walkthrough Videos & Admin Overview Stats
    # ------------------------------------------------------------------
    def record_walkthrough_video(
        self,
        environment_id: str,
        filename: str,
        file_path: str | Path,
        size_mb: float = 0.0,
        duration_s: float = 0.0,
        width: int = 0,
        height: int = 0,
        fps: float = 0.0,
        status: str = "uploaded",
        actor_role: str | None = None,
    ) -> dict[str, Any]:
        self._check_admin(actor_role)
        if self.get_environment(environment_id) is None:
            raise ValueError(f"Environment not found: {environment_id}")
        vid_id = f"vid_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO walkthrough_videos (
                    video_id, environment_id, filename, file_path,
                    size_mb, duration_s, width, height, fps, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    vid_id,
                    environment_id,
                    filename,
                    str(file_path),
                    float(size_mb),
                    float(duration_s),
                    int(width),
                    int(height),
                    float(fps),
                    status,
                    now,
                ),
            )
        return {
            "video_id": vid_id,
            "environment_id": environment_id,
            "filename": filename,
            "file_path": str(file_path),
            "size_mb": round(float(size_mb), 2),
            "duration_s": round(float(duration_s), 2),
            "width": int(width),
            "height": int(height),
            "fps": round(float(fps), 2),
            "status": status,
            "created_at": now,
        }

    def update_walkthrough_video_status(
        self,
        video_id: str,
        status: str,
        actor_role: str | None = None,
    ) -> None:
        self._check_admin(actor_role)
        with self._connect() as conn:
            conn.execute("UPDATE walkthrough_videos SET status = ? WHERE video_id = ?", (status, video_id))

    def list_walkthrough_videos(self, environment_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM walkthrough_videos"
        params: list[Any] = []
        if environment_id is not None:
            query += " WHERE environment_id = ?"
            params.append(environment_id)
        query += " ORDER BY created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def get_admin_overview_stats(self) -> dict[str, int]:
        with self._connect() as conn:
            total_envs = conn.execute("SELECT COUNT(*) FROM environments").fetchone()[0]
            pub_envs = conn.execute("SELECT COUNT(*) FROM environments WHERE COALESCE(is_published, 0) = 1").fetchone()[
                0
            ]
            slam_count = conn.execute("SELECT COUNT(*) FROM slam_maps").fetchone()[0]
            vid_count = conn.execute("SELECT COUNT(*) FROM walkthrough_videos").fetchone()[0]
            loc_count = conn.execute("SELECT COUNT(*) FROM locations").fetchone()[0]
            conn_count = conn.execute("SELECT COUNT(*) FROM connections").fetchone()[0]
        return {
            "environments": int(total_envs),
            "published_environments": int(pub_envs),
            "slam_maps": int(slam_count),
            "videos_uploaded": int(vid_count),
            "locations": int(loc_count),
            "connections": int(conn_count),
        }

    # ------------------------------------------------------------------
    # Full Map Backup Export / Restore (.zip)
    # ------------------------------------------------------------------
    def create_backup_zip(self, environment_id: str) -> bytes:
        """Package environment JSON + SLAM map artifacts into an exportable zip archive."""
        env_json = self.export_environment_json(environment_id)
        slam_maps = self.list_slam_maps(environment_id)
        ocr_rows = self.list_ocr_detections(environment_id)
        links = self.list_floor_links(environment_id)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("environment.json", env_json)
            zf.writestr(
                "slam_metadata.json",
                json.dumps({"slam_maps": slam_maps, "ocr_detections": ocr_rows, "floor_links": links}, indent=2),
            )
            for m in slam_maps:
                mdir = Path(m["map_dir"])
                if mdir.exists():
                    for p in mdir.rglob("*"):
                        if p.is_file():
                            rel = p.relative_to(mdir).as_posix()
                            zf.write(p, arcname=f"maps/{m['map_id']}/{rel}")
        return buf.getvalue()

    def import_backup_zip(
        self,
        zip_bytes: bytes,
        new_name: str | None = None,
        actor_role: str | None = None,
    ) -> dict[str, Any]:
        """Restore an exported zip backup safely with path-traversal checks."""
        self._check_admin(actor_role)
        with zipfile.ZipFile(io.BytesIO(zip_bytes), mode="r") as zf:
            names = zf.namelist()
            if "environment.json" not in names:
                raise ValueError("Backup zip missing environment.json.")
            env_json = zf.read("environment.json").decode("utf-8")
            created_env = self.import_environment_json(env_json, new_name=new_name, actor_role=actor_role)
            env_id = created_env["environment_id"]
            if "slam_metadata.json" in names:
                meta = json.loads(zf.read("slam_metadata.json").decode("utf-8"))
                for m in meta.get("slam_maps", []):
                    old_mid = m["map_id"]
                    new_mid = _slugify(f"{env_id}_{m.get('floor', 'ground')}", "map")
                    target_dir = safe_resolve_under(self.maps_dir, new_mid)
                    target_dir.mkdir(parents=True, exist_ok=True)
                    prefix = f"maps/{old_mid}/"
                    for member in names:
                        if member.startswith(prefix) and not member.endswith("/"):
                            rel = member[len(prefix) :]
                            dest = safe_resolve_under(target_dir, rel)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.write_bytes(zf.read(member))
                    if (target_dir / "manifest.json").exists():
                        mres = load_map_artifacts(target_dir)
                        self.save_slam_map(
                            env_id,
                            m.get("floor", "Ground"),
                            mres,
                            camera_id=m.get("camera_id", ""),
                            scale_method=m.get("scale_method", "uncalibrated"),
                            map_id=new_mid,
                            actor_role=actor_role,
                        )
            return created_env
