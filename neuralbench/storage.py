"""SQLite persistence layer for benchmark runs, comparisons, and imported CUDA results."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from neuralbench.config import DATA_DIR, DB_PATH


class RunStore:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_runs (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    name TEXT NOT NULL,
                    device TEXT NOT NULL,
                    is_imported INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    summary_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_runs_cat_time ON benchmark_runs(category, created_at DESC)"
            )

    def save_run(
        self,
        category: str,
        name: str,
        device: str,
        summary: Dict[str, Any],
        payload: Dict[str, Any],
        is_imported: bool = False,
    ) -> Dict[str, Any]:
        run_id = uuid.uuid4().hex[:12]
        created_at = time.time()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO benchmark_runs
                    (id, category, name, device, is_imported, created_at, summary_json, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    category,
                    name,
                    device,
                    1 if is_imported else 0,
                    created_at,
                    json.dumps(summary),
                    json.dumps(payload),
                ),
            )
        return {
            "id": run_id,
            "category": category,
            "name": name,
            "device": device,
            "is_imported": is_imported,
            "created_at": created_at,
            "summary": summary,
            "payload": payload,
        }

    def list_runs(self, category: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        query = (
            "SELECT id, category, name, device, is_imported, created_at, summary_json "
            "FROM benchmark_runs "
        )
        params: List[Any] = []
        if category:
            query += "WHERE category = ? "
            params.append(category)
        query += "ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            {
                "id": r["id"],
                "category": r["category"],
                "name": r["name"],
                "device": r["device"],
                "is_imported": bool(r["is_imported"]),
                "created_at": r["created_at"],
                "summary": json.loads(r["summary_json"]),
            }
            for r in rows
        ]

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            r = conn.execute(
                "SELECT * FROM benchmark_runs WHERE id = ?", (run_id,)
            ).fetchone()
        if not r:
            return None
        return {
            "id": r["id"],
            "category": r["category"],
            "name": r["name"],
            "device": r["device"],
            "is_imported": bool(r["is_imported"]),
            "created_at": r["created_at"],
            "summary": json.loads(r["summary_json"]),
            "payload": json.loads(r["payload_json"]),
        }

    def delete_run(self, run_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM benchmark_runs WHERE id = ?", (run_id,))
            return cur.rowcount > 0

    def latest_by_category(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for cat in ("matmul", "training", "inference", "batch", "cuda_import"):
            rows = self.list_runs(category=cat, limit=1)
            if rows:
                out[cat] = rows[0]
        return out


_store: Optional[RunStore] = None


def get_store() -> RunStore:
    global _store
    if _store is None:
        _store = RunStore()
    return _store
