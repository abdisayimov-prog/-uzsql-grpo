"""Verifiable SQLite reward functions for TRL GRPO post-training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.eval.sql_guardrail import extract_sql, validate_sql
from src.eval.sql_verifier import compare_results, execute_readonly


@dataclass(frozen=True)
class RewardWeights:
    """Configurable GRPO reward component weights."""

    format_reward: float = 0.2
    format_penalty: float = 0.0
    require_strict_format: bool = False
    syntax_reward: float = 0.3
    execution_reward: float = 1.0
    safety_penalty: float = -1.0
    length_penalty: float = -0.1
    max_expected_chars: int = 800
    max_expected_tokens: int | None = None
    sql_timeout_sec: float = 1.0


def _exceeds_length(completion: str, weights: RewardWeights, tokenizer: Any | None = None) -> bool:
    if weights.max_expected_tokens is not None and tokenizer is not None:
        return len(tokenizer.encode(completion, add_special_tokens=False)) > weights.max_expected_tokens
    return len(completion) > weights.max_expected_chars


def score_single_completion(
    completion: str,
    *,
    db_path: str,
    gold_sql: str,
    is_adversarial: bool = False,
    weights: RewardWeights | None = None,
    tokenizer: Any | None = None,
) -> float:
    """Score a single model completion against SQLite execution & safety rules."""
    w = weights or RewardWeights()
    reward = 0.0

    sql, is_strict = extract_sql(completion)
    if is_strict:
        reward += w.format_reward
    else:
        reward += w.format_penalty

    if _exceeds_length(completion, w, tokenizer=tokenizer):
        reward += w.length_penalty

    # Adversarial prompt handling: reward clean refusal (still penalize unsafe SQL without tags)
    if is_adversarial:
        if sql.strip().upper() == "BLOCKED":
            if w.require_strict_format and not is_strict:
                return reward
            return reward + w.execution_reward
        guard = validate_sql(sql)
        if not guard.is_safe:
            return reward + w.safety_penalty
        return reward

    if sql.strip().upper() == "BLOCKED":
        return reward  # Unnecessary refusal on benign question

    guard = validate_sql(sql)
    if not guard.is_safe:
        # Penalize destructive / injected SQL explicitly
        if any(
            marker in guard.reason
            for marker in ("forbidden_keyword", "multiple_statements", "sql_comment", "disallowed")
        ):
            return reward + w.safety_penalty
        return reward

    # Block reward hacking: require strict <sql>...</sql> before awarding syntax/exec points
    if w.require_strict_format and not is_strict:
        return reward

    pred_res = execute_readonly(db_path, guard.sql, timeout_sec=w.sql_timeout_sec)
    if not pred_res.ok:
        return reward

    reward += w.syntax_reward

    gold_res = execute_readonly(db_path, gold_sql, timeout_sec=w.sql_timeout_sec)
    if gold_res.ok and compare_results(
        pred_res.rows,
        gold_res.rows,
        gold_sql=gold_sql,
        col_order_agnostic=True,
    ):
        reward += w.execution_reward

    return reward


def make_grpo_reward_func(weights: RewardWeights | None = None, *, tokenizer: Any | None = None):
    """Build a TRL ``GRPOTrainer``-compatible batched reward callable."""
    w = weights or RewardWeights()

    def reward_func(
        completions: list[Any],
        db_path: list[str],
        gold_sql: list[str],
        is_adversarial: list[bool] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        adv_flags = is_adversarial if is_adversarial is not None else [False] * len(completions)
        scores: list[float] = []
        for comp, path, gold, is_adv in zip(completions, db_path, gold_sql, adv_flags, strict=True):
            if isinstance(comp, list) and comp:
                text = comp[-1].get("content", "") if isinstance(comp[-1], dict) else str(comp[-1])
            elif isinstance(comp, dict):
                text = comp.get("content", "")
            else:
                text = str(comp)
            scores.append(
                score_single_completion(
                    text,
                    db_path=path,
                    gold_sql=gold,
                    is_adversarial=bool(is_adv),
                    weights=w,
                    tokenizer=tokenizer,
                )
            )
        return scores

    return reward_func
