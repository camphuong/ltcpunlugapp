"""Lưu trữ SQLite cho Smart Detox AI (hồ sơ test, thử thách, nhiệm vụ và đánh giá cuối)."""
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "smart_detox_ai.db"


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS challenges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                client_id TEXT NOT NULL DEFAULT 'default',
                created_at TEXT NOT NULL,
                duration_days INTEGER NOT NULL,
                goal TEXT NOT NULL,
                initial_profile_json TEXT NOT NULL,
                initial_prediction_json TEXT NOT NULL,
                final_profile_json TEXT,
                final_prediction_json TEXT,
                status TEXT NOT NULL DEFAULT 'active'
            )
            """
        )
        existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(challenges)").fetchall()}
        if "client_id" not in existing_cols:
            conn.execute("ALTER TABLE challenges ADD COLUMN client_id TEXT NOT NULL DEFAULT 'default'")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS challenge_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                challenge_id INTEGER NOT NULL,
                day_number INTEGER NOT NULL,
                task_title TEXT NOT NULL,
                completed INTEGER NOT NULL DEFAULT 0,
                note TEXT DEFAULT '',
                completed_at TEXT
            )
            """
        )
        conn.commit()


def create_challenge_record(
    duration_days: int,
    goal: str,
    initial_profile: Dict[str, Any],
    initial_prediction: Dict[str, Any],
    daily_tasks: List[Dict[str, Any]],
    client_id: str = "default",
) -> int:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            """
            INSERT INTO challenges (
                client_id, created_at, duration_days, goal, initial_profile_json, initial_prediction_json, status
            ) VALUES (?, ?, ?, ?, ?, ?, 'active')
            """,
            (
                client_id,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                int(duration_days),
                goal,
                json.dumps(initial_profile, ensure_ascii=False),
                json.dumps(initial_prediction, ensure_ascii=False),
            ),
        )
        cid = int(cur.lastrowid)
        for t in daily_tasks:
            conn.execute(
                """
                INSERT INTO challenge_tasks (challenge_id, day_number, task_title, completed, note)
                VALUES (?, ?, ?, 0, '')
                """,
                (cid, int(t["day_number"]), t["task_title"]),
            )
        conn.commit()
        return cid


def get_active_challenge(client_id: str = "default") -> Optional[Dict[str, Any]]:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            """
            SELECT id, created_at, duration_days, goal,
                   initial_profile_json, initial_prediction_json,
                   final_profile_json, final_prediction_json, status
            FROM challenges
            WHERE client_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (client_id,),
        ).fetchone()
        if not row:
            return None
        tasks_rows = conn.execute(
            """
            SELECT id, day_number, task_title, completed, note, completed_at
            FROM challenge_tasks
            WHERE challenge_id = ?
            ORDER BY day_number ASC, id ASC
            """,
            (row[0],),
        ).fetchall()

    tasks = [
        {
            "id": t[0],
            "day_number": t[1],
            "task_title": t[2],
            "completed": bool(t[3]),
            "note": t[4] or "",
            "completed_at": t[5],
        }
        for t in tasks_rows
    ]
    return {
        "id": row[0],
        "created_at": row[1],
        "duration_days": row[2],
        "goal": row[3],
        "initial_profile": json.loads(row[4]),
        "initial_prediction": json.loads(row[5]),
        "final_profile": json.loads(row[6]) if row[6] else None,
        "final_prediction": json.loads(row[7]) if row[7] else None,
        "status": row[8],
        "tasks": tasks,
    }


def _recalculate_challenge_status(conn: sqlite3.Connection, challenge_id: int) -> None:
    counts = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(completed), 0) FROM challenge_tasks WHERE challenge_id = ?",
        (int(challenge_id),),
    ).fetchone()
    total_t, done_t = int(counts[0]), int(counts[1])
    new_status = "completed" if (total_t > 0 and done_t == total_t) else "active"
    conn.execute("UPDATE challenges SET status = ? WHERE id = ?", (new_status, int(challenge_id)))


def get_task_info(task_id: int) -> Optional[Dict[str, Any]]:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            """
            SELECT t.id, t.challenge_id, t.day_number, t.completed, t.completed_at, c.client_id
            FROM challenge_tasks t
            JOIN challenges c ON c.id = t.challenge_id
            WHERE t.id = ?
            """,
            (int(task_id),),
        ).fetchone()
    if not row:
        return None
    return {
        "id": row[0],
        "challenge_id": row[1],
        "day_number": row[2],
        "completed": bool(row[3]),
        "completed_at": row[4],
        "client_id": row[5],
    }


def update_task_completion(task_id: int, completed: bool, note: str = "") -> None:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            UPDATE challenge_tasks
            SET completed = ?, note = ?, completed_at = ?
            WHERE id = ?
            """,
            (
                1 if completed else 0,
                note,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S") if completed else None,
                int(task_id),
            ),
        )
        cid_row = conn.execute(
            "SELECT challenge_id FROM challenge_tasks WHERE id = ?",
            (int(task_id),),
        ).fetchone()
        if cid_row:
            _recalculate_challenge_status(conn, cid_row[0])
        conn.commit()


def add_challenge_task(challenge_id: int, day_number: int, task_title: str) -> None:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO challenge_tasks (challenge_id, day_number, task_title, completed, note)
            VALUES (?, ?, ?, 0, '')
            """,
            (int(challenge_id), int(day_number), task_title.strip()),
        )
        _recalculate_challenge_status(conn, challenge_id)
        conn.commit()


def update_challenge_task_title(task_id: int, task_title: str) -> None:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "UPDATE challenge_tasks SET task_title = ? WHERE id = ?",
            (task_title.strip(), int(task_id)),
        )
        conn.commit()


def delete_challenge_task(task_id: int) -> None:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        cid_row = conn.execute(
            "SELECT challenge_id FROM challenge_tasks WHERE id = ?",
            (int(task_id),),
        ).fetchone()
        conn.execute("DELETE FROM challenge_tasks WHERE id = ?", (int(task_id),))
        if cid_row:
            _recalculate_challenge_status(conn, cid_row[0])
        conn.commit()


def get_completed_challenges_summary(client_id: str = "default") -> Dict[str, Any]:
    """Đếm tổng số cây đã phát triển (mỗi ngày hoàn thành 100% nhiệm vụ = 1 cây) theo từng client_id."""
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT t.challenge_id, t.day_number, c.created_at, c.duration_days, c.goal,
                   COUNT(t.id) AS total_tasks,
                   COALESCE(SUM(t.completed), 0) AS done_tasks,
                   MAX(t.completed_at) AS last_completed_at
            FROM challenge_tasks t
            JOIN challenges c ON c.id = t.challenge_id
            WHERE c.client_id = ?
            GROUP BY t.challenge_id, t.day_number
            HAVING total_tasks > 0 AND done_tasks = total_tasks
            ORDER BY t.challenge_id ASC, t.day_number ASC
            """,
            (client_id,),
        ).fetchall()
    sprouts = [
        {
            "challenge_id": r[0],
            "day_number": r[1],
            "created_at": r[7] or r[2],
            "duration_days": r[3],
            "goal": r[4],
            "total_tasks": r[5],
        }
        for r in rows
    ]
    return {"completed_challenges_count": len(sprouts), "sprouts": sprouts}


def save_final_assessment_db(
    challenge_id: int,
    final_profile: Dict[str, Any],
    final_prediction: Dict[str, Any],
) -> None:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            UPDATE challenges
            SET final_profile_json = ?, final_prediction_json = ?, status = 'completed'
            WHERE id = ?
            """,
            (
                json.dumps(final_profile, ensure_ascii=False),
                json.dumps(final_prediction, ensure_ascii=False),
                int(challenge_id),
            ),
        )
        conn.commit()


def clear_challenges_db(client_id: str = "default") -> None:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "DELETE FROM challenge_tasks WHERE challenge_id IN (SELECT id FROM challenges WHERE client_id = ?)",
            (client_id,),
        )
        conn.execute("DELETE FROM challenges WHERE client_id = ?", (client_id,))
        conn.commit()
