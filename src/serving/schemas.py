"""Pydantic request/response schemas for the UzSQL-GRPO FastAPI service."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    db_name: str = Field(..., examples=["ecommerce_uz"], description="Configured SQLite schema name.")
    question: str = Field(..., min_length=2, max_length=500, description="Uzbek natural language question.")
    custom_schema: str | None = Field(default=None, max_length=2500, description="Optional DDL override.")


class PredictResponse(BaseModel):
    sql: str
    is_safe: bool
    blocked_reason: str | None = None
    backend: str
    generation_latency_ms: float


class QueryResponse(PredictResponse):
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    execution_latency_ms: float = 0.0
    error: str | None = None
