"""Create leakage-free schema-grouped train/val/test splits with Uzbek script & noise augmentation."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from src.uz_utils.noise import inject_apostrophe_noise, inject_typo_noise
from src.uz_utils.normalize import normalize_uzbek
from src.uz_utils.translit import latin_to_cyrillic


def _apply_variant(question_uz: str, variant: str, rng: random.Random) -> str:
    clean = normalize_uzbek(question_uz)
    if variant == "cyrillic":
        return latin_to_cyrillic(clean)
    if variant == "apostrophe_noise":
        return inject_apostrophe_noise(clean, rng=rng)
    if variant == "typo_noise":
        return inject_typo_noise(clean, rng=rng)
    return clean


def split_by_schema(
    records: list[dict],
    *,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Group records by ``schema_hash`` so no DB schema leaks across train/val/test."""
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        groups[rec["schema_hash"]].append(rec)

    schema_keys = list(groups.keys())
    rng.shuffle(schema_keys)

    total = len(records)
    train_target = int(total * train_ratio)
    val_target = int(total * val_ratio)

    train_rows, val_rows, test_rows = [], [], []
    for key in schema_keys:
        bucket = groups[key]
        if len(train_rows) < train_target:
            train_rows.extend(bucket)
        elif len(val_rows) < val_target:
            val_rows.extend(bucket)
        else:
            test_rows.extend(bucket)
    return train_rows, val_rows, test_rows


def augment_split(records: list[dict], *, seed: int = 42) -> list[dict]:
    """Assign realistic Uzbek script/noise variants (55% Latin, 25% Cyrillic, 10% apostrophe, 10% typo)."""
    rng = random.Random(seed)
    variants = ["clean_latin", "cyrillic", "apostrophe_noise", "typo_noise"]
    weights = [0.55, 0.25, 0.10, 0.10]

    augmented: list[dict] = []
    for rec in records:
        variant = rng.choices(variants, weights=weights, k=1)[0]
        q_aug = _apply_variant(rec["question_uz"], variant, rng)
        augmented.append(
            {
                "schema_hash": rec["schema_hash"],
                "context": rec["context"],
                "question": q_aug,
                "question_en": rec.get("question_en", ""),
                "sql": rec["sql"],
                "variant": variant,
                "is_adversarial": False,
            }
        )
    return augmented


def main() -> None:
    parser = argparse.ArgumentParser(description="Build schema-grouped splits with Uzbek augmentation.")
    parser.add_argument("--input", default="data/raw/source_uz.jsonl")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    train_raw, val_raw, test_raw = split_by_schema(records, seed=args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, subset, s in [
        ("train", train_raw, args.seed),
        ("val", val_raw, args.seed + 1),
        ("test", test_raw, args.seed + 2),
    ]:
        aug = augment_split(subset, seed=s)
        path = out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in aug:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(aug)} rows -> {path}")


if __name__ == "__main__":
    main()
