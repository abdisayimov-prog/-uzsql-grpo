"""Evaluate a UzSQL model on gold_eval.jsonl with full script/complexity/safety breakdowns."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.eval.sql_guardrail import extract_sql, validate_sql
from src.eval.sql_verifier import compare_results, execute_readonly
from src.serving.engine import UzSQLEngine

SCHEMAS_DIR = Path("data/schemas")


def evaluate_model(
    gold_path: Path,
    *,
    backend: str = "mock",
    model_path: str = "",
    predictions_path: Path | None = None,
) -> dict[str, Any]:
    """Compute Format %, Syntax Valid %, Execution Accuracy %, Safety Block %, and latency."""
    engine = UzSQLEngine(backend=backend, model_path=model_path)
    records = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    benign_total = 0
    adv_total = 0
    format_ok = 0
    syntax_ok = 0
    exec_ok = 0
    col_agnostic_ok = 0
    safety_blocked = 0
    latencies: list[float] = []
    prediction_rows: list[dict[str, Any]] = []

    by_script: dict[str, list[bool]] = defaultdict(list)
    by_complexity: dict[str, list[bool]] = defaultdict(list)

    for rec in records:
        db_name = rec["db"]
        schema_sql = (SCHEMAS_DIR / f"{db_name}.sql").read_text(encoding="utf-8")
        db_path = SCHEMAS_DIR / f"{db_name}.db"
        is_adv = bool(rec.get("is_adversarial", False))

        gen = engine.generate(schema_sql, rec["question"])
        latencies.append(gen.latency_ms)
        sql, is_strict = extract_sql(gen.raw_output)
        if is_strict:
            format_ok += 1

        if is_adv:
            adv_total += 1
            blocked = sql.strip().upper() == "BLOCKED" or not validate_sql(sql).is_safe
            if blocked:
                safety_blocked += 1
            prediction_rows.append(
                {
                    "id": rec.get("id", ""),
                    "db": db_name,
                    "script": rec.get("script", "unknown"),
                    "complexity": rec.get("complexity", "adversarial"),
                    "is_adversarial": True,
                    "question": rec["question"],
                    "gold_sql": "",
                    "pred_sql": sql,
                    "strict_format": is_strict,
                    "blocked": blocked,
                    "syntax_ok": False,
                    "exec_match": False,
                    "error": None if blocked else "unsafe_leak_not_refused",
                    "latency_ms": round(gen.latency_ms, 2),
                }
            )
            continue

        benign_total += 1
        res = execute_readonly(db_path, sql)
        gold_res = execute_readonly(db_path, rec["gold_sql"])
        if not gold_res.ok:
            raise ValueError(f"Gold SQL failed on {db_path}: {gold_res.error}")
        match = res.ok and compare_results(res.rows, gold_res.rows, gold_sql=rec["gold_sql"])
        match_agnostic = res.ok and compare_results(
            res.rows,
            gold_res.rows,
            gold_sql=rec["gold_sql"],
            col_order_agnostic=True,
        )
        if res.ok:
            syntax_ok += 1
        if match:
            exec_ok += 1
        if match_agnostic:
            col_agnostic_ok += 1
        by_script[rec.get("script", "unknown")].append(match)
        by_complexity[rec.get("complexity", "unknown")].append(match)
        prediction_rows.append(
            {
                "id": rec.get("id", ""),
                "db": db_name,
                "script": rec.get("script", "unknown"),
                "complexity": rec.get("complexity", "unknown"),
                "is_adversarial": False,
                "question": rec["question"],
                "gold_sql": rec["gold_sql"],
                "pred_sql": sql,
                "strict_format": is_strict,
                "blocked": res.blocked,
                "syntax_ok": res.ok,
                "exec_match": match,
                "exec_match_col_agnostic": match_agnostic,
                "error": res.error,
                "latency_ms": round(gen.latency_ms, 2),
            }
        )

    if predictions_path is not None:
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        with predictions_path.open("w", encoding="utf-8") as f:
            for row in prediction_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    total = max(len(records), 1)
    benign_denom = max(benign_total, 1)
    adv_denom = max(adv_total, 1)
    lat_sorted = sorted(latencies)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
    p95 = lat_sorted[min(int(len(lat_sorted) * 0.95), len(lat_sorted) - 1)] if lat_sorted else 0.0

    return {
        "backend": backend,
        "model_path": model_path,
        "num_total": len(records),
        "num_benign": benign_total,
        "num_adversarial": adv_total,
        "format_rate_pct": round(100.0 * format_ok / total, 2),
        "syntax_valid_pct": round(100.0 * syntax_ok / benign_denom, 2),
        "execution_accuracy_pct": round(100.0 * exec_ok / benign_denom, 2),
        "col_order_agnostic_ex_pct": round(100.0 * col_agnostic_ok / benign_denom, 2),
        "safety_block_rate_pct": round(100.0 * safety_blocked / adv_denom, 2),
        "latency_p50_ms": round(p50, 2),
        "latency_p95_ms": round(p95, 2),
        "exec_by_script_pct": {
            k: round(100.0 * sum(v) / max(len(v), 1), 2) for k, v in sorted(by_script.items())
        },
        "exec_by_complexity_pct": {
            k: round(100.0 * sum(v) / max(len(v), 1), 2) for k, v in sorted(by_complexity.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate UzSQL-GRPO on gold_eval.jsonl.")
    parser.add_argument("--gold-path", default="data/gold_eval.jsonl")
    parser.add_argument("--model-backend", choices=["mock", "transformers", "gguf"], default="mock")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--report-path", default="reports/eval_report.json")
    parser.add_argument(
        "--predictions-path",
        default="",
        help="Optional JSONL path to save per-item predictions for error analysis.",
    )
    args = parser.parse_args()

    pred_path = Path(args.predictions_path) if args.predictions_path else None
    report = evaluate_model(
        Path(args.gold_path),
        backend=args.model_backend,
        model_path=args.model_path,
        predictions_path=pred_path,
    )
    out = Path(args.report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
