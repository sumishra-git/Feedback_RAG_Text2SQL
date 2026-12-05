"""
Execution Engine (Section 3.11).

Executes a candidate SQL query against the target BIRD SQLite database,
enforcing the 30-second timeout specified in the methodology. Queries that
exceed the timeout are treated as execution failures and routed to the
Feedback Controller, same as any other SQLite error.
"""
from __future__ import annotations

import multiprocessing as mp
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from src.config import settings


@dataclass
class ExecutionResult:
    success: bool
    rows: list[tuple] | None = None
    error_message: str | None = None
    timed_out: bool = False


def _run_query_in_process(db_path: str, sql: str, conn_queue: mp.Queue) -> None:
    """Runs in a separate process so a runaway query can be hard-killed on timeout."""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.execute(sql)
        rows = cursor.fetchall()
        conn.close()
        conn_queue.put(("ok", rows))
    except Exception as exc:  # noqa: BLE001 — we want to forward *any* DB error verbatim
        conn_queue.put(("error", str(exc)))


class ExecutionEngine:
    def __init__(self, timeout_seconds: int | None = None):
        self.timeout_seconds = timeout_seconds or settings.execution_timeout_seconds

    def execute(self, db_path: Path, sql: str) -> ExecutionResult:
        queue: mp.Queue = mp.Queue()
        process = mp.Process(
            target=_run_query_in_process, args=(str(db_path), sql, queue)
        )
        process.start()
        process.join(timeout=self.timeout_seconds)

        if process.is_alive():
            process.terminate()
            process.join()
            return ExecutionResult(
                success=False,
                error_message=f"Query exceeded {self.timeout_seconds}-second limit",
                timed_out=True,
            )

        if queue.empty():
            return ExecutionResult(
                success=False, error_message="Query process exited without a result"
            )

        status, payload = queue.get()
        if status == "ok":
            return ExecutionResult(success=True, rows=payload)
        return ExecutionResult(success=False, error_message=payload)
