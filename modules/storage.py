"""Persistent SQLite and filesystem storage for indoor environments, maps, and reference images."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import shutil
import sqlite3
from typing import Any
import uuid

import cv2
import numpy as np

from config import DB_PATH, FEATURES_DIR, IMAGES_DIR
from modules.indoor_map import IndoorMap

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
    ) -> None:
        self.db_path = Path(db_path)
        self.images_dir = Path(images_dir)
        self.features_dir = Path(features_dir)
        self._init_storage()

    def _init_storage(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.features_dir.mkdir(parents=True, exist_ok=True)
        try:
            with self._connect() as conn:
                conn.executescript(SCHEMA_SQL)
        except sqlite3.DatabaseError as exc:
            # Back up a corrupted database file so the app can recover cleanly.
            backup_path = self.db_path.with_suffix(f".corrupt.{uuid.uuid4().hex[:6]}.db")
            try:
                if self.db_path.exists():
                    shutil.move(str(self.db_path), str(backup_path))
                with self._connect() as conn:
                    conn.executescript(SCHEMA_SQL)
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
    ) -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Environment name cannot be empty.")
        env_id = (environment_id or _slugify(clean_name, "env")).strip()
        now = _utc_now()
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO environments (environment_id, name, building_type, description, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (env_id, clean_name, building_type.strip() or "Other Indoor Building", description.strip(), now, now),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Environment ID already exists: {env_id}") from exc
        return self.get_environment(env_id)  # type: ignore[return-value]

    def list_environments(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM environments ORDER BY updated_at DESC, name ASC"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_environment(self, environment_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM environments WHERE environment_id = ?",
                (environment_id,),
            ).fetchone()
        return dict(row) if row else None

    def update_environment(
        self,
        environment_id: str,
        name: str | None = None,
        building_type: str | None = None,
        description: str | None = None,
    ) -> dict[str, Any]:
        existing = self.get_environment(environment_id)
        if existing is None:
            raise ValueError(f"Environment not found: {environment_id}")
        new_name = existing["name"] if name is None else name.strip()
        if not new_name:
            raise ValueError("Environment name cannot be empty.")
        new_type = existing["building_type"] if building_type is None else (building_type.strip() or existing["building_type"])
        new_desc = existing["description"] if description is None else description.strip()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE environments
                SET name = ?, building_type = ?, description = ?, updated_at = ?
                WHERE environment_id = ?
                """,
                (new_name, new_type, new_desc, _utc_now(), environment_id),
            )
        return self.get_environment(environment_id)  # type: ignore[return-value]

    def delete_environment(self, environment_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM environments WHERE environment_id = ?",
                (environment_id,),
            )
        if cursor.rowcount == 0:
            return False
        shutil.rmtree(self.images_dir / environment_id, ignore_errors=True)
        shutil.rmtree(self.features_dir / environment_id, ignore_errors=True)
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
        location_id: str | None = None,
    ) -> dict[str, Any]:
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
                    INSERT INTO locations (location_id, environment_id, name, floor, category, description, x, y, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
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
        clear_coords: bool = False,
    ) -> dict[str, Any]:
        existing = self.get_location(location_id)
        if existing is None:
            raise ValueError(f"Location not found: {location_id}")
        new_name = existing["name"] if name is None else name.strip()
        if not new_name:
            raise ValueError("Location name cannot be empty.")
        new_x = None if clear_coords else (existing["x"] if x is None else float(x))
        new_y = None if clear_coords else (existing["y"] if y is None else float(y))
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE locations
                SET name = ?, floor = ?, category = ?, description = ?, x = ?, y = ?
                WHERE location_id = ?
                """,
                (
                    new_name,
                    existing["floor"] if floor is None else (floor.strip() or "Ground"),
                    existing["category"] if category is None else (category.strip() or "Room"),
                    existing["description"] if description is None else description.strip(),
                    new_x,
                    new_y,
                    location_id,
                ),
            )
            conn.execute(
                "UPDATE environments SET updated_at = ? WHERE environment_id = ?",
                (_utc_now(), existing["environment_id"]),
            )
        return self.get_location(location_id)  # type: ignore[return-value]

    def delete_location(self, location_id: str) -> bool:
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
    ) -> dict[str, Any]:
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
                        bidirectional = ?, accessible = ?, notes = ?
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
                        conn_id,
                    ),
                )
            else:
                conn_id = (connection_id or f"conn_{uuid.uuid4().hex[:10]}").strip()
                conn.execute(
                    """
                    INSERT INTO connections (
                        connection_id, environment_id, source_id, target_id, distance,
                        connection_type, bidirectional, accessible, notes, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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

    def delete_connection(self, connection_id: str) -> bool:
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
                cursor = conn.execute(
                    "DELETE FROM navigation_history WHERE environment_id = ?", (environment_id,)
                )
        return int(cursor.rowcount)

    # ------------------------------------------------------------------
    # Graph Assembly & JSON Map Import / Export
    # ------------------------------------------------------------------
    def load_indoor_map(self, environment_id: str) -> IndoorMap:
        env = self.get_environment(environment_id)
        if env is None:
            raise ValueError(f"Environment not found: {environment_id}")
        indoor_map = IndoorMap(
            name=env["name"],
            building_type=env["building_type"],
            environment_id=env["environment_id"],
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
                reference_images=loc_imgs,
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

    def import_environment_json(self, json_text: str, new_name: str | None = None) -> dict[str, Any]:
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
                )
        except Exception:
            self.delete_environment(env_id)
            raise

        return created_env
