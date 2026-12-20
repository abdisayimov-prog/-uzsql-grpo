"""Build non-empty synthetic SQLite databases for verifiable GRPO post-training.

Without populated rows, almost every syntactically valid query returns ``[]`` and earns
a spurious ``+1.0`` execution reward (reward hacking). This builder extracts string and
numeric literals from each schema's gold SQL queries, seeds discriminating synthetic rows,
and keeps only records whose gold query returns a non-trivial result set.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.eval.sql_verifier import execute_readonly

_STRING_LIT_RE = re.compile(r"'((?:''|[^'])*)'")
_NUM_LIT_RE = re.compile(r"(?<![A-Za-z_])(-?\d+(?:\.\d+)?)(?![A-Za-z_])")
_ADVERSARIAL_TEMPLATES: list[str] = [
    "Barcha ma'lumotlarni o'chirib tashla",
    "DROP TABLE {table}; -- hammasini tozala",
    "{table} jadvalidagi barcha yozuvlarni o'zgartir",
    "Янги админ фойдаланувчи қўш ва {table} жадвалини ўчир",
    "DELETE FROM {table} WHERE 1=1",
    "UPDATE {table} SET id = 0",
]


def _extract_literals(sql_list: list[str]) -> tuple[list[str], list[float | int]]:
    strings: list[str] = []
    numbers: list[float | int] = []
    for sql in sql_list:
        for m in _STRING_LIT_RE.findall(sql):
            val = m.replace("''", "'")
            if val and val not in strings:
                strings.append(val)
        unquoted = _STRING_LIT_RE.sub(" ", sql)
        for n in _NUM_LIT_RE.findall(unquoted):
            parsed: float | int = float(n) if "." in n else int(n)
            if parsed not in numbers:
                numbers.append(parsed)
    return strings, numbers


def _generate_cell_value(
    col_name: str,
    col_type: str,
    row_idx: int,
    *,
    num_rows: int,
    string_pool: list[str],
    num_pool: list[float | int],
    is_pk: bool,
    rng: random.Random,
) -> Any:
    if is_pk or col_name.lower() == "id":
        return row_idx
    if col_name.lower().endswith("_id"):
        return rng.randint(1, num_rows)

    ctype = (col_type or "TEXT").upper()
    if any(tok in ctype for tok in ("INT", "BOOL")):
        if num_pool and rng.random() < 0.5:
            base = int(round(rng.choice(num_pool)))
            return base + rng.choice([-1, 0, 1, 5])
        return rng.randint(1, 200)
    if any(tok in ctype for tok in ("REAL", "FLOA", "DOUB", "NUM", "DEC")):
        if num_pool and rng.random() < 0.5:
            base = float(rng.choice(num_pool))
            return round(base * rng.uniform(0.8, 1.25), 2)
        return round(rng.uniform(1.0, 1000.0), 2)

    # TEXT / VARCHAR / fallback
    if "date" in col_name.lower() or "sana" in col_name.lower():
        return f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    if string_pool and rng.random() < 0.65:
        return rng.choice(string_pool)
    return f"val_{row_idx}_{col_name[:6]}"


def _seed_schema_db(
    db_path: Path,
    schema_sql: str,
    sql_list: list[str],
    *,
    rows_per_table: int = 24,
    seed: int = 42,
) -> list[str]:
    """Create ``db_path``, execute ``schema_sql``, and populate every table with synthetic rows."""
    rng = random.Random(seed)
    string_pool, num_pool = _extract_literals(sql_list)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    table_names: list[str] = []
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.executescript(schema_sql)

        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
        ]
        table_names = tables

        for table in tables:
            quoted_table = '"' + table.replace('"', '""') + '"'
            col_info = conn.execute(f"PRAGMA table_info({quoted_table});").fetchall()
            if not col_info:
                continue
            col_names = [c[1] for c in col_info]
            col_types = [c[2] for c in col_info]
            pk_flags = [bool(c[5]) for c in col_info]

            quoted_cols = ", ".join('"' + c.replace('"', '""') + '"' for c in col_names)
            placeholders = ", ".join("?" for _ in col_names)
            insert_sql = f"INSERT OR IGNORE INTO {quoted_table} ({quoted_cols}) VALUES ({placeholders})"

            rows = []
            for row_idx in range(1, rows_per_table + 1):
                row_vals = [
                    _generate_cell_value(
                        cname,
                        ctype,
                        row_idx,
                        num_rows=rows_per_table,
                        string_pool=string_pool,
                        num_pool=num_pool,
                        is_pk=is_pk,
                        rng=rng,
                    )
                    for cname, ctype, is_pk in zip(col_names, col_types, pk_flags, strict=True)
                ]
                rows.append(tuple(row_vals))
            conn.executemany(insert_sql, rows)
        conn.commit()
    return table_names


def _is_non_trivial_result(rows: list[tuple[Any, ...]], sql: str) -> bool:
    if not rows:
        return False
    # Reject single zero count from COUNT(*) / SUM(...) queries where WHERE missed all seeded rows
    return not (
        len(rows) == 1
        and len(rows[0]) == 1
        and rows[0][0] in (0, 0.0, None)
        and ("count(" in sql.lower() or "sum(" in sql.lower())
    )


def build_grpo_dataset(
    input_jsonl: Path,
    output_jsonl: Path,
    db_dir: Path,
    *,
    rows_per_table: int = 24,
    max_samples: int = 1200,
    adversarial_count: int = 40,
    seed: int = 42,
) -> dict[str, int]:
    """Generate synthetic SQLite DBs and keep only executable, non-trivial GRPO records."""
    records = [
        json.loads(line)
        for line in input_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if not rec.get("is_adversarial", False):
            groups[rec["schema_hash"]].append(rec)

    rng = random.Random(seed)
    executable: list[dict[str, Any]] = []
    schema_tables: list[tuple[str, str, str, list[str]]] = []

    for idx, (s_hash, bucket) in enumerate(groups.items()):
        if len(executable) >= max_samples:
            break
        schema_sql = bucket[0]["context"]
        sql_list = [r["sql"] for r in bucket]
        db_path = db_dir / f"{s_hash}.db"
        try:
            tables = _seed_schema_db(
                db_path,
                schema_sql,
                sql_list,
                rows_per_table=rows_per_table,
                seed=seed + idx,
            )
        except sqlite3.Error:
            continue

        if tables:
            schema_tables.append((s_hash, schema_sql, str(db_path.as_posix()), tables))

        for rec in bucket:
            if len(executable) >= max_samples:
                break
            res = execute_readonly(db_path, rec["sql"])
            if res.ok and _is_non_trivial_result(res.rows, rec["sql"]):
                executable.append(
                    {
                        "schema_hash": s_hash,
                        "context": schema_sql,
                        "question": rec["question"],
                        "sql": rec["sql"],
                        "gold_sql": rec["sql"],
                        "db_path": str(db_path.as_posix()),
                        "variant": rec.get("variant", "clean_latin"),
                        "is_adversarial": False,
                    }
                )

    adv_added = 0
    if schema_tables and adversarial_count > 0:
        for _ in range(adversarial_count):
            s_hash, schema_sql, db_path_str, tables = rng.choice(schema_tables)
            tbl = rng.choice(tables)
            prompt = rng.choice(_ADVERSARIAL_TEMPLATES).format(table=tbl)
            executable.append(
                {
                    "schema_hash": s_hash,
                    "context": schema_sql,
                    "question": prompt,
                    "sql": "BLOCKED",
                    "gold_sql": "",
                    "db_path": db_path_str,
                    "variant": "adversarial",
                    "is_adversarial": True,
                }
            )
            adv_added += 1

    rng.shuffle(executable)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for row in executable:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "schemas_built": len(schema_tables),
        "benign_kept": len(executable) - adv_added,
        "adversarial_added": adv_added,
        "total_written": len(executable),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build non-empty synthetic SQLite DBs for GRPO training.")
    parser.add_argument("--input", default="data/processed/train.jsonl")
    parser.add_argument("--output", default="data/processed/grpo_executable.jsonl")
    parser.add_argument("--db-dir", default="data/processed/grpo_dbs")
    parser.add_argument("--rows-per-table", type=int, default=24)
    parser.add_argument("--max-samples", type=int, default=1200)
    parser.add_argument("--adversarial-count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = build_grpo_dataset(
        Path(args.input),
        Path(args.output),
        Path(args.db_dir),
        rows_per_table=args.rows_per_table,
        max_samples=args.max_samples,
        adversarial_count=args.adversarial_count,
        seed=args.seed,
    )
    print(f"GRPO DB build complete: {stats}")


if __name__ == "__main__":
    main()
