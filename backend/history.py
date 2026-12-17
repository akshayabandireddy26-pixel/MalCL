import sqlite3
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
DB_DIR = ROOT / "data" / "history"
DB_PATH = DB_DIR / "malcl_history.db"


def get_connection():
    DB_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                model_type TEXT NOT NULL,
                model_version TEXT,
                source TEXT NOT NULL,
                sample_index INTEGER,
                predicted_class_id INTEGER,
                predicted_label TEXT,
                confidence REAL,
                true_label TEXT,
                is_correct INTEGER,
                feedback_label TEXT,
                feedback_notes TEXT
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_predictions_created
            ON predictions(created_at)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_predictions_model
            ON predictions(model_type)
        """)


def save_prediction(
    model_type,
    prediction,
    source="manual",
    sample_index=None,
    true_label=None,
    model_version=None
):
    init_db()

    predicted_id = prediction.get("class_id")
    predicted_label = prediction.get("family", str(predicted_id))
    confidence = prediction.get("confidence")

    is_correct = None
    if true_label is not None:
        try:
            is_correct = int(int(predicted_id) == int(true_label))
        except (TypeError, ValueError):
            is_correct = None

    with get_connection() as conn:
        cursor = conn.execute("""
            INSERT INTO predictions (
                created_at, model_type, model_version, source,
                sample_index, predicted_class_id, predicted_label,
                confidence, true_label, is_correct
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now(timezone.utc).isoformat(),
            model_type,
            model_version,
            source,
            sample_index,
            predicted_id,
            str(predicted_label),
            confidence,
            None if true_label is None else str(true_label),
            is_correct
        ))

        return cursor.lastrowid


def get_predictions(limit=50, offset=0, model_type=None):
    init_db()

    query = "SELECT * FROM predictions"
    params = []

    if model_type:
        query += " WHERE model_type = ?"
        params.append(model_type)

    query += " ORDER BY id DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]


def get_prediction_count():
    init_db()

    with get_connection() as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()[0]


def update_feedback(prediction_id, feedback_label, notes=None):
    init_db()

    with get_connection() as conn:
        cursor = conn.execute("""
            UPDATE predictions
            SET feedback_label = ?, feedback_notes = ?
            WHERE id = ?
        """, (feedback_label, notes, prediction_id))

        return cursor.rowcount > 0
