"""Fetch, filter, and deduplicate Text-to-SQL records compatible with SQLite."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from pathlib import Path

from src.eval.sql_guardrail import validate_sql

_CREATE_TABLE_RE = re.compile(r"\bCREATE\s+TABLE\b", flags=re.IGNORECASE)


def schema_hash(context: str) -> str:
    """Stable hash of normalized DB schema to prevent data leakage across splits."""
    norm = re.sub(r"\s+", " ", context.strip().lower())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:12]


def is_sqlite_compatible(context: str, answer: str) -> bool:
    """Verify DDL parses cleanly in an in-memory SQLite DB and query passes read-only guardrail."""
    guard = validate_sql(answer)
    if not guard.is_safe:
        return False
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(context)
        conn.execute(f"EXPLAIN QUERY PLAN {guard.sql}")
        return True
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def fetch_and_filter(
    *,
    dataset_name: str = "b-mc2/sql-create-context",
    output_path: Path = Path("data/raw/source_filtered.jsonl"),
    max_samples: int = 5000,
    max_tables: int = 3,
    max_schema_chars: int = 1200,
) -> int:
    """Download HF dataset, filter to SQLite-compatible 1-3 table SELECT queries, and save JSONL."""
    from datasets import load_dataset  # Lazy import so lightweight envs don't need datasets

    ds = load_dataset(dataset_name, split="train")
    seen_pairs: set[str] = set()
    kept = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for row in ds:
            if kept >= max_samples:
                break
            context = (row.get("context") or "").strip()
            question = (row.get("question") or "").strip()
            answer = (row.get("answer") or "").strip()

            if not context or not question or not answer:
                continue
            if len(context) > max_schema_chars:
                continue
            if len(_CREATE_TABLE_RE.findall(context)) > max_tables:
                continue

            dedup_key = hashlib.sha1(
                f"{schema_hash(context)}::{question.lower()}::{answer.lower()}".encode("utf-8")
            ).hexdigest()
            if dedup_key in seen_pairs:
                continue

            if not is_sqlite_compatible(context, answer):
                continue

            seen_pairs.add(dedup_key)
            record = {
                "schema_hash": schema_hash(context),
                "context": context,
                "question_en": question,
                "sql": answer if answer.endswith(";") else f"{answer};",
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1

    print(f"Saved {kept} SQLite-compatible deduplicated samples to {output_path}")
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & filter SQLite-compatible Text-to-SQL data.")
    parser.add_argument("--dataset", default="b-mc2/sql-create-context")
    parser.add_argument("--output", default="data/raw/source_filtered.jsonl")
    parser.add_argument("--max-samples", type=int, default=5000)
    parser.add_argument("--max-tables", type=int, default=3)
    parser.add_argument("--max-schema-chars", type=int, default=1200)
    args = parser.parse_args()
    fetch_and_filter(
        dataset_name=args.dataset,
        output_path=Path(args.output),
        max_samples=args.max_samples,
        max_tables=args.max_tables,
        max_schema_chars=args.max_schema_chars,
    )


if __name__ == "__main__":
    main()
