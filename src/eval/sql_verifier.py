"""Read-only SQLite execution verifier with timeout & order-aware result comparison."""

from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .sql_guardrail import validate_sql

_ORDER_BY_RE = re.compile(r"\border\s+by\b", flags=re.IGNORECASE)


@dataclass(frozen=True)
class ExecutionResult:
    """Structured result from executing a query against SQLite."""

    ok: bool
    columns: list[str]
    rows: list[tuple[Any, ...]]
    latency_ms: float
    error: str | None = None
    blocked: bool = False


def _normalize_value(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, str):
        return value.strip()
    return value


def _normalize_row(row: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(_normalize_value(v) for v in row)


def execute_readonly(
    db_path: str | Path,
    sql: str,
    *,
    timeout_sec: float = 1.0,
    max_rows: int = 500,
) -> ExecutionResult:
    """Execute a validated read-only SELECT query with timeout protection."""
    guard = validate_sql(sql)
    if not guard.is_safe:
        return ExecutionResult(
            ok=False,
            columns=[],
            rows=[],
            latency_ms=0.0,
            error=f"blocked:{guard.reason}",
            blocked=True,
        )

    resolved = Path(db_path).resolve()
    if not resolved.exists():
        return ExecutionResult(
            ok=False,
            columns=[],
            rows=[],
            latency_ms=0.0,
            error=f"db_not_found:{resolved}",
        )

    uri = f"file:{resolved.as_posix()}?mode=ro"
    deadline = time.monotonic() + timeout_sec
    start = time.perf_counter()

    def _check_timeout() -> int:
        return 1 if time.monotonic() > deadline else 0

    try:
        conn = sqlite3.connect(uri, uri=True, timeout=timeout_sec)
        try:
            conn.set_progress_handler(_check_timeout, 10_000)
            cursor = conn.execute(guard.sql)
            columns = [desc[0] for desc in (cursor.description or [])]
            rows = [tuple(r) for r in cursor.fetchmany(max_rows)]
        finally:
            conn.close()
        latency_ms = (time.perf_counter() - start) * 1000.0
        return ExecutionResult(ok=True, columns=columns, rows=rows, latency_ms=latency_ms)
    except sqlite3.OperationalError as exc:
        latency_ms = (time.perf_counter() - start) * 1000.0
        msg = "timeout" if "interrupted" in str(exc).lower() else str(exc)
        return ExecutionResult(ok=False, columns=[], rows=[], latency_ms=latency_ms, error=msg)
    except sqlite3.Error as exc:
        latency_ms = (time.perf_counter() - start) * 1000.0
        return ExecutionResult(ok=False, columns=[], rows=[], latency_ms=latency_ms, error=str(exc))


def _cell_sort_key(value: Any) -> tuple[int, str]:
    """Type-safe canonical sort key for mixed SQLite cell values (None, num, str, bytes)."""
    if value is None:
        return (0, "")
    if isinstance(value, bool):
        return (1, "1" if value else "0")
    if isinstance(value, (int, float)):
        return (2, f"{float(value):.4f}")
    if isinstance(value, str):
        return (3, value)
    return (4, repr(value))


def _canonicalize_row_col_agnostic(row: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(sorted(_normalize_row(row), key=_cell_sort_key))


def compare_results(
    pred_rows: list[tuple[Any, ...]],
    gold_rows: list[tuple[Any, ...]],
    *,
    gold_sql: str = "",
    col_order_agnostic: bool = False,
) -> bool:
    """Compare predicted and gold SQLite result sets.

    * Respects row order when ``gold_sql`` contains ``ORDER BY``.
    * Otherwise compares normalized rows as multisets (order-insensitive, duplicate-aware).
    * When ``col_order_agnostic=True``, treats ``(COUNT(*), shahar)`` and ``(shahar, COUNT(*))``
      as equivalent rows (useful for fair evaluation and GRPO reward signal).
    """
    if col_order_agnostic:
        norm_pred = [_canonicalize_row_col_agnostic(r) for r in pred_rows]
        norm_gold = [_canonicalize_row_col_agnostic(r) for r in gold_rows]
    else:
        norm_pred = [_normalize_row(r) for r in pred_rows]
        norm_gold = [_normalize_row(r) for r in gold_rows]

    if _ORDER_BY_RE.search(gold_sql):
        return norm_pred == norm_gold
    return Counter(norm_pred) == Counter(norm_gold)


def verify_sql_against_gold(
    db_path: str | Path,
    pred_sql: str,
    gold_sql: str,
    *,
    timeout_sec: float = 1.0,
) -> tuple[bool, ExecutionResult]:
    """Execute both ``pred_sql`` and ``gold_sql`` and return ``(is_match, pred_result)``."""
    pred_res = execute_readonly(db_path, pred_sql, timeout_sec=timeout_sec)
    if not pred_res.ok:
        return False, pred_res

    gold_res = execute_readonly(db_path, gold_sql, timeout_sec=timeout_sec)
    if not gold_res.ok:
        raise ValueError(f"Gold SQL failed on {db_path}: {gold_res.error}")

    is_match = compare_results(pred_res.rows, gold_res.rows, gold_sql=gold_sql)
    return is_match, pred_res
