"""Idempotent SQLite schema migrations, indexes, and foreign keys."""

from __future__ import annotations

import sqlite3
from typing import Callable


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return any(row[1] == column for row in rows)


def _add_column_if_missing(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    if not _column_exists(conn, table, column):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def _mig_001_indexes_and_users(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('admin', 'user')),
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_locations_env ON locations(environment_id);
        CREATE INDEX IF NOT EXISTS idx_ref_images_loc ON reference_images(location_id);
        CREATE INDEX IF NOT EXISTS idx_ref_images_env ON reference_images(environment_id);
        CREATE INDEX IF NOT EXISTS idx_connections_env ON connections(environment_id);
        CREATE INDEX IF NOT EXISTS idx_history_env_ts ON navigation_history(environment_id, timestamp);
        """)


def _mig_002_calibration_slam_ocr(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS camera_profiles (
            camera_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            fx REAL NOT NULL,
            fy REAL NOT NULL,
            cx REAL NOT NULL,
            cy REAL NOT NULL,
            dist_coeffs_json TEXT NOT NULL,
            reprojection_error REAL,
            is_calibrated INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS slam_maps (
            map_id TEXT PRIMARY KEY,
            environment_id TEXT NOT NULL,
            floor TEXT NOT NULL DEFAULT 'Ground',
            engine TEXT NOT NULL DEFAULT 'pycolmap',
            camera_id TEXT NOT NULL DEFAULT '',
            map_dir TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'ready',
            scale_factor REAL NOT NULL DEFAULT 1.0,
            is_scale_calibrated INTEGER NOT NULL DEFAULT 0,
            scale_method TEXT NOT NULL DEFAULT 'uncalibrated',
            scale_error_m REAL,
            lost_segments_json TEXT NOT NULL DEFAULT '[]',
            metrics_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (environment_id) REFERENCES environments(environment_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS slam_keyframes (
            keyframe_id TEXT NOT NULL,
            map_id TEXT NOT NULL,
            frame_idx INTEGER NOT NULL,
            timestamp_s REAL NOT NULL,
            image_path TEXT NOT NULL,
            position_xyz_json TEXT NOT NULL,
            heading_deg REAL NOT NULL,
            orb_kp_count INTEGER NOT NULL DEFAULT 0,
            node_id TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (map_id, keyframe_id),
            FOREIGN KEY (map_id) REFERENCES slam_maps(map_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS ocr_detections (
            ocr_id TEXT PRIMARY KEY,
            map_id TEXT NOT NULL,
            environment_id TEXT NOT NULL,
            text TEXT NOT NULL,
            normalized_text TEXT NOT NULL,
            confidence REAL NOT NULL DEFAULT 0.0,
            frame_count INTEGER NOT NULL DEFAULT 1,
            source_keyframes_json TEXT NOT NULL DEFAULT '[]',
            position_xyz_json TEXT NOT NULL DEFAULT '[0, 0, 0]',
            nearest_node_id TEXT NOT NULL DEFAULT '',
            admin_confirmed INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (map_id) REFERENCES slam_maps(map_id) ON DELETE CASCADE,
            FOREIGN KEY (environment_id) REFERENCES environments(environment_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS floor_links (
            link_id TEXT PRIMARY KEY,
            environment_id TEXT NOT NULL,
            source_map_id TEXT NOT NULL,
            source_node_id TEXT NOT NULL,
            target_map_id TEXT NOT NULL,
            target_node_id TEXT NOT NULL,
            connection_type TEXT NOT NULL DEFAULT 'stairs',
            distance_m REAL NOT NULL DEFAULT 4.0,
            accessible INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (environment_id) REFERENCES environments(environment_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_slam_maps_env ON slam_maps(environment_id);
        CREATE INDEX IF NOT EXISTS idx_ocr_env ON ocr_detections(environment_id);
        CREATE INDEX IF NOT EXISTS idx_ocr_map ON ocr_detections(map_id);
        CREATE INDEX IF NOT EXISTS idx_floor_links_env ON floor_links(environment_id);
        """)


def _mig_003_graph_source_and_env_meta(conn: sqlite3.Connection) -> None:
    _add_column_if_missing(conn, "environments", "ocr_patterns_json", "TEXT NOT NULL DEFAULT ''")
    _add_column_if_missing(conn, "locations", "z", "REAL")
    _add_column_if_missing(conn, "locations", "map_id", "TEXT NOT NULL DEFAULT ''")
    _add_column_if_missing(conn, "locations", "node_source", "TEXT NOT NULL DEFAULT 'manual'")
    _add_column_if_missing(conn, "locations", "confirmed", "INTEGER NOT NULL DEFAULT 1")
    _add_column_if_missing(conn, "connections", "node_source", "TEXT NOT NULL DEFAULT 'manual'")
    _add_column_if_missing(conn, "connections", "confirmed", "INTEGER NOT NULL DEFAULT 1")
    _add_column_if_missing(conn, "connections", "disabled", "INTEGER NOT NULL DEFAULT 0")


def _mig_004_qr_code_anchors(conn: sqlite3.Connection) -> None:
    _add_column_if_missing(conn, "locations", "qr_code", "TEXT NOT NULL DEFAULT ''")


def _mig_005_publish_and_videos(conn: sqlite3.Connection) -> None:
    _add_column_if_missing(conn, "environments", "is_published", "INTEGER NOT NULL DEFAULT 0")
    _add_column_if_missing(conn, "environments", "published_at", "TEXT NOT NULL DEFAULT ''")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS walkthrough_videos (
            video_id TEXT PRIMARY KEY,
            environment_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_path TEXT NOT NULL,
            size_mb REAL NOT NULL DEFAULT 0.0,
            duration_s REAL NOT NULL DEFAULT 0.0,
            width INTEGER NOT NULL DEFAULT 0,
            height INTEGER NOT NULL DEFAULT 0,
            fps REAL NOT NULL DEFAULT 0.0,
            status TEXT NOT NULL DEFAULT 'uploaded',
            created_at TEXT NOT NULL,
            FOREIGN KEY (environment_id) REFERENCES environments(environment_id) ON DELETE CASCADE
        );
        """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_videos_env ON walkthrough_videos(environment_id);")


MIGRATIONS: list[tuple[int, str, Callable[[sqlite3.Connection], None]]] = [
    (1, "indexes_and_users", _mig_001_indexes_and_users),
    (2, "calibration_slam_ocr_floor_links", _mig_002_calibration_slam_ocr),
    (3, "graph_source_and_env_meta", _mig_003_graph_source_and_env_meta),
    (4, "qr_code_anchors", _mig_004_qr_code_anchors),
    (5, "publish_and_walkthrough_videos", _mig_005_publish_and_videos),
]


def apply_migrations(conn: sqlite3.Connection) -> list[int]:
    """Run any pending SQLite schema migrations idempotently."""
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
        """)
    applied_rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
    applied = {int(row[0]) for row in applied_rows}
    newly_applied: list[int] = []
    for version, name, fn in MIGRATIONS:
        if version not in applied:
            fn(conn)
            conn.execute(
                "INSERT INTO schema_migrations (version, name) VALUES (?, ?)",
                (version, name),
            )
            newly_applied.append(version)
    return newly_applied
