"""SQLite persistence and analytics helpers for SmartBin Vision."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "smartbin.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id TEXT NOT NULL,
    predicted_class TEXT NOT NULL,
    confidence REAL NOT NULL,
    inference_ms REAL NOT NULL,
    probabilities_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_class ON predictions (predicted_class);
CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions (created_at);
"""


def get_db_path(db_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the SQLite database path from argument, SMARTBIN_DB_PATH, or default."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.environ.get("SMARTBIN_DB_PATH", "").strip()
    if env_path:
        return Path(env_path)
    return DEFAULT_DB_PATH


@contextmanager
def _connect(db_path: Optional[Union[str, Path]] = None) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with row access and automatic cleanup."""
    resolved = get_db_path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Optional[Union[str, Path]] = None) -> Path:
    """Initialize the SQLite predictions table and indexes."""
    resolved = get_db_path(db_path)
    with _connect(resolved) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    return resolved


def insert_prediction(
    device_id: str,
    predicted_class: str,
    confidence: float,
    inference_ms: float,
    probabilities: Union[Mapping[str, float], str],
    created_at: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> int:
    """Insert a prediction log row using parameterized SQL and return its row id."""
    prob_json = (
        probabilities
        if isinstance(probabilities, str)
        else json.dumps(dict(probabilities), sort_keys=True)
    )
    timestamp = created_at or datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                device_id,
                predicted_class,
                confidence,
                inference_ms,
                probabilities_json,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                device_id,
                predicted_class,
                float(confidence),
                float(inference_ms),
                prob_json,
                timestamp,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_recent_logs(
    limit: int = 20,
    db_path: Optional[Union[str, Path]] = None,
) -> list[dict[str, Any]]:
    """Return the most recent prediction rows ordered newest first."""
    safe_limit = max(1, int(limit))
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                device_id,
                predicted_class,
                confidence,
                inference_ms,
                probabilities_json,
                created_at
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()

    return [
        {
            "id": int(row["id"]),
            "device_id": row["device_id"],
            "predicted_class": row["predicted_class"],
            "confidence": float(row["confidence"]),
            "inference_ms": float(row["inference_ms"]),
            "probabilities": json.loads(row["probabilities_json"]),
            "probabilities_json": row["probabilities_json"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def get_stats(db_path: Optional[Union[str, Path]] = None) -> dict[str, Any]:
    """Return SQL GROUP BY analytics across predicted classes."""
    with _connect(db_path) as conn:
        summary = conn.execute(
            """
            SELECT
                COUNT(*) AS total_predictions,
                COALESCE(AVG(inference_ms), 0.0) AS avg_inference_ms
            FROM predictions
            """
        ).fetchone()
        grouped = conn.execute(
            """
            SELECT
                predicted_class,
                COUNT(*) AS count,
                AVG(confidence) AS avg_confidence,
                AVG(inference_ms) AS avg_inference_ms
            FROM predictions
            GROUP BY predicted_class
            ORDER BY count DESC, predicted_class ASC
            """
        ).fetchall()

    return {
        "total_predictions": int(summary["total_predictions"]),
        "avg_inference_ms": round(float(summary["avg_inference_ms"]), 4),
        "by_class": [
            {
                "predicted_class": row["predicted_class"],
                "count": int(row["count"]),
                "avg_confidence": round(float(row["avg_confidence"]), 6),
                "avg_inference_ms": round(float(row["avg_inference_ms"]), 4),
            }
            for row in grouped
        ],
    }


def delete_prediction(
    log_id: int,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    """Delete a single prediction row by id and return whether a row was removed."""
    with _connect(db_path) as conn:
        cursor = conn.execute("DELETE FROM predictions WHERE id = ?", (int(log_id),))
        conn.commit()
        return cursor.rowcount > 0


def clear_predictions(db_path: Optional[Union[str, Path]] = None) -> int:
    """Delete all prediction rows, reset sqlite_sequence if present, and return deleted count."""
    with _connect(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM predictions").fetchone()
        deleted_count = int(row["cnt"]) if row is not None else 0
        conn.execute("DELETE FROM predictions")
        try:
            conn.execute("DELETE FROM sqlite_sequence WHERE name = 'predictions'")
        except sqlite3.OperationalError:
            pass
        conn.commit()
        return deleted_count
