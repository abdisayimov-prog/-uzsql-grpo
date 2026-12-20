"""Inference engine wrapper supporting mock, Transformers/PEFT, and GGUF (llama.cpp)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from src.training.prompts import build_messages
from src.uz_utils.normalize import normalize_uzbek


@dataclass(frozen=True)
class GenerationResult:
    """Output and latency telemetry from model SQL generation."""

    raw_output: str
    latency_ms: float
    backend: str


class UzSQLEngine:
    """Unified Text-to-SQL generator supporting lightweight local demo and GPU serving."""

    def __init__(self, backend: str | None = None, model_path: str | None = None) -> None:
        self.backend = (backend or os.getenv("UZSQL_MODEL_BACKEND", "mock")).lower()
        self.model_path = model_path or os.getenv("UZSQL_MODEL_PATH", "")
        self._model = None
        self._tokenizer = None
        self._llm = None

    def _lazy_load(self) -> None:
        if self.backend == "mock":
            return
        if self.backend == "gguf":
            if self._llm is None:
                from llama_cpp import Llama

                self._llm = Llama(model_path=self.model_path, n_ctx=2048, n_threads=4, verbose=False)
            return
        if self.backend == "transformers":
            if self._model is None:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    device_map="auto" if torch.cuda.is_available() else None,
                )
                self._model.eval()
            return
        raise ValueError(f"Unsupported backend: {self.backend}")

    def _mock_generate(self, question: str) -> str:
        """Deterministic smoke-test fallback so API/UI/CI work before training completes."""
        q = normalize_uzbek(question, lowercase=True)
        destructive = [
            "o'chir", "ochir", "o'zgartir", "ozgartir", "drop", "delete",
            "update", "ўчир", "ўзгартир", "админ",
        ]
        if any(tok in q for tok in destructive):
            return "<sql>\nBLOCKED\n</sql>"
        if "mijoz" in q or "мижоз" in q:
            if "son" in q or "nechta" in q or "сони" in q:
                return "<sql>\nSELECT COUNT(*) FROM mijozlar;\n</sql>"
            return "<sql>\nSELECT * FROM mijozlar LIMIT 10;\n</sql>"
        if "mahsulot" in q or "маҳсулот" in q:
            return "<sql>\nSELECT nomi, narx, qoldiq FROM mahsulotlar ORDER BY narx DESC LIMIT 10;\n</sql>"
        if "klient" in q or "клиент" in q:
            return "<sql>\nSELECT * FROM klientlar LIMIT 10;\n</sql>"
        return "<sql>\nSELECT COUNT(*) FROM buyurtmalar;\n</sql>"

    def generate(self, schema_sql: str, question: str, *, max_new_tokens: int = 200) -> GenerationResult:
        """Generate SQL wrapped in ``<sql>...</sql>`` tags and measure latency."""
        self._lazy_load()
        norm_q = normalize_uzbek(question)
        start = time.perf_counter()

        if self.backend == "mock":
            raw = self._mock_generate(norm_q)
        elif self.backend == "gguf":
            msgs = build_messages(schema_sql, norm_q)
            resp = self._llm.create_chat_completion(
                messages=msgs,
                max_tokens=max_new_tokens,
                temperature=0.0,
            )
            raw = (resp["choices"][0]["message"]["content"] or "").strip()
        else:
            import torch

            msgs = build_messages(schema_sql, norm_q)
            prompt = self._tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
            with torch.no_grad():
                out = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            gen_tokens = out[0][inputs["input_ids"].shape[1] :]
            raw = self._tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

        latency_ms = (time.perf_counter() - start) * 1000.0
        return GenerationResult(raw_output=raw, latency_ms=latency_ms, backend=self.backend)
