"""Latency & throughput benchmark for UzSQL-GRPO serving backends (FP16 vs GGUF vs mock)."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from src.serving.engine import UzSQLEngine

SCHEMAS_DIR = Path("data/schemas")
DEFAULT_PROMPTS: list[tuple[str, str]] = [
    ("ecommerce_uz", "Toshkent shahridagi mijozlar soni nechta?"),
    ("ecommerce_uz", "Eng qimmat 5 ta mahsulotni nomi va narxi bilan chiqaring"),
    ("ecommerce_uz", "Har bir kategoriya bo'yicha jami sotilgan summani ko'rsating"),
    ("banking_uz", "USD valyutasidagi barcha hisoblarning jami balansini toping"),
    ("banking_uz", "Бизнес сегментдаги клиентларнинг фаол ҳисоблари сонини топинг"),
]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(int(len(ordered) * pct), len(ordered) - 1)
    return ordered[idx]


def benchmark(
    *,
    backend: str = "mock",
    model_path: str = "",
    runs: int = 20,
    warmup: int = 3,
    gpu_hourly_usd: float = 0.0,
) -> dict[str, Any]:
    """Measure generation latency (p50/p95/mean), throughput, and rough 1k-query cost."""
    engine = UzSQLEngine(backend=backend, model_path=model_path)
    prompts = [
        ((SCHEMAS_DIR / f"{db}.sql").read_text(encoding="utf-8"), q)
        for db, q in DEFAULT_PROMPTS
    ]

    for i in range(warmup):
        schema_sql, q = prompts[i % len(prompts)]
        engine.generate(schema_sql, q)

    latencies_ms: list[float] = []
    approx_chars = 0
    wall_start = time.perf_counter()
    for i in range(runs):
        schema_sql, q = prompts[i % len(prompts)]
        res = engine.generate(schema_sql, q)
        latencies_ms.append(res.latency_ms)
        approx_chars += len(res.raw_output)
    wall_sec = max(time.perf_counter() - wall_start, 1e-9)

    mean_ms = statistics.mean(latencies_ms)
    approx_toks = approx_chars / 4.0  # Rough 4 chars/token estimate for SQL outputs
    cost_per_1k = (mean_ms * 1000.0 / 1000.0 / 3600.0) * gpu_hourly_usd if gpu_hourly_usd > 0 else 0.0

    return {
        "backend": backend,
        "model_path": model_path,
        "runs": runs,
        "warmup": warmup,
        "latency_mean_ms": round(mean_ms, 3),
        "latency_p50_ms": round(_percentile(latencies_ms, 0.50), 3),
        "latency_p95_ms": round(_percentile(latencies_ms, 0.95), 3),
        "latency_min_ms": round(min(latencies_ms), 3),
        "latency_max_ms": round(max(latencies_ms), 3),
        "throughput_req_per_sec": round(runs / wall_sec, 2),
        "approx_out_tok_per_sec": round(approx_toks / wall_sec, 2),
        "est_cost_per_1k_queries_usd": round(cost_per_1k, 5),
        "gpu_hourly_usd": gpu_hourly_usd,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark UzSQL-GRPO inference latency.")
    parser.add_argument("--model-backend", choices=["mock", "transformers", "gguf"], default="mock")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--gpu-hourly-usd", type=float, default=0.0)
    parser.add_argument("--output", default="reports/latency_benchmark.json")
    args = parser.parse_args()

    stats = benchmark(
        backend=args.model_backend,
        model_path=args.model_path,
        runs=args.runs,
        warmup=args.warmup,
        gpu_hourly_usd=args.gpu_hourly_usd,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
