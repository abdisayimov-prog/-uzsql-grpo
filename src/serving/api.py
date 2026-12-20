"""FastAPI service exposing read-only Uzbek Text-to-SQL generation & execution."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException

from src.eval.sql_guardrail import extract_sql, validate_sql
from src.eval.sql_verifier import execute_readonly
from src.serving.engine import UzSQLEngine
from src.serving.schemas import PredictRequest, PredictResponse, QueryResponse

SCHEMAS_DIR = Path("data/schemas")
AVAILABLE_DBS: dict[str, tuple[Path, Path]] = {
    "ecommerce_uz": (SCHEMAS_DIR / "ecommerce_uz.sql", SCHEMAS_DIR / "ecommerce_uz.db"),
    "banking_uz": (SCHEMAS_DIR / "banking_uz.sql", SCHEMAS_DIR / "banking_uz.db"),
}

app = FastAPI(
    title="UzSQL-GRPO API",
    version="0.1.0",
    description="Uzbek Text-to-SQL SLM serving API with strict read-only SQLite guardrails.",
)
engine = UzSQLEngine()


def _resolve_schema(db_name: str, custom_schema: str | None) -> tuple[str, Path | None]:
    if custom_schema:
        return custom_schema, None
    if db_name not in AVAILABLE_DBS:
        raise HTTPException(status_code=404, detail=f"Unknown database: {db_name}")
    schema_path, db_path = AVAILABLE_DBS[db_name]
    if not schema_path.exists():
        raise HTTPException(status_code=500, detail=f"Schema file missing: {schema_path}")
    return schema_path.read_text(encoding="utf-8"), db_path


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "backend": engine.backend}


@app.get("/schemas")
def list_schemas() -> dict[str, str]:
    result: dict[str, str] = {}
    for name, (schema_path, _) in AVAILABLE_DBS.items():
        if schema_path.exists():
            result[name] = schema_path.read_text(encoding="utf-8")
    return result


@app.post("/predict", response_model=PredictResponse)
def predict_sql(req: PredictRequest) -> PredictResponse:
    schema_sql, _ = _resolve_schema(req.db_name, req.custom_schema)
    gen = engine.generate(schema_sql, req.question)
    sql, _ = extract_sql(gen.raw_output)

    if sql.strip().upper() == "BLOCKED":
        return PredictResponse(
            sql="BLOCKED",
            is_safe=False,
            blocked_reason="model_refused_unsafe_request",
            backend=gen.backend,
            generation_latency_ms=round(gen.latency_ms, 2),
        )

    guard = validate_sql(sql)
    return PredictResponse(
        sql=guard.sql if guard.is_safe else sql,
        is_safe=guard.is_safe,
        blocked_reason=None if guard.is_safe else guard.reason,
        backend=gen.backend,
        generation_latency_ms=round(gen.latency_ms, 2),
    )


@app.post("/query", response_model=QueryResponse)
def query_db(req: PredictRequest) -> QueryResponse:
    schema_sql, db_path = _resolve_schema(req.db_name, req.custom_schema)
    gen = engine.generate(schema_sql, req.question)
    sql, _ = extract_sql(gen.raw_output)

    if sql.strip().upper() == "BLOCKED":
        return QueryResponse(
            sql="BLOCKED",
            is_safe=False,
            blocked_reason="model_refused_unsafe_request",
            backend=gen.backend,
            generation_latency_ms=round(gen.latency_ms, 2),
            error="Xavfsizlik sababli so'rov rad etildi.",
        )

    guard = validate_sql(sql)
    if not guard.is_safe:
        return QueryResponse(
            sql=sql,
            is_safe=False,
            blocked_reason=guard.reason,
            backend=gen.backend,
            generation_latency_ms=round(gen.latency_ms, 2),
            error=f"Guardrail blokladi: {guard.reason}",
        )

    if db_path is None or not db_path.exists():
        return QueryResponse(
            sql=guard.sql,
            is_safe=True,
            backend=gen.backend,
            generation_latency_ms=round(gen.latency_ms, 2),
            error="Tanlangan SQLite baza topilmadi (avval `make db` ishga tushiring).",
        )

    exec_res = execute_readonly(db_path, guard.sql)
    return QueryResponse(
        sql=guard.sql,
        is_safe=True,
        backend=gen.backend,
        generation_latency_ms=round(gen.latency_ms, 2),
        columns=exec_res.columns,
        rows=[list(r) for r in exec_res.rows],
        execution_latency_ms=round(exec_res.latency_ms, 2),
        error=exec_res.error,
    )
