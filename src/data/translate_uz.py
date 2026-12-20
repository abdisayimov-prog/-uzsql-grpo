"""Translate English Text-to-SQL questions to Uzbek via free NLLB or optional LLM API."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv

from src.uz_utils.normalize import normalize_uzbek

_QUOTED_OR_IDENT_RE = re.compile(r"(`[^`]+`|(?<!\w)'[^']+'(?!\w)|\"[^\"]+\"|\b\d+(?:\.\d+)?\b)")
_LEFTOVER_PH_RE = re.compile(r"__PH\d+__|__\s*PH\s*\d+\s*__", flags=re.IGNORECASE)


def _record_key(rec: dict) -> str:
    return f"{rec.get('schema_hash', '')}::{rec.get('question_en', '').strip().lower()}::{rec.get('sql', '').strip().lower()}"


def mask_literals(text: str) -> tuple[str, dict[str, str]]:
    """Protect quoted strings, identifiers, and numbers from being mangled during translation."""
    placeholders: dict[str, str] = {}

    def _replace(match: re.Match[str]) -> str:
        key = f"__PH{len(placeholders)}__"
        placeholders[key] = match.group(0)
        return key

    masked = _QUOTED_OR_IDENT_RE.sub(_replace, text)
    return masked, placeholders


def unmask_literals(text: str, placeholders: dict[str, str]) -> str:
    """Restore protected literals back into translated text (tolerating minor spacing edits)."""
    restored = text
    for key, value in placeholders.items():
        if key in restored:
            restored = restored.replace(key, value)
        else:
            idx = key.replace("__PH", "").replace("__", "")
            restored = re.sub(
                rf"__\s*PH\s*{idx}\s*__",
                lambda _, v=value: v,
                restored,
                flags=re.IGNORECASE,
            )
    return restored


def _check_quality(src_en: str, dst_uz: str, placeholders: dict[str, str]) -> bool:
    if not dst_uz or len(dst_uz) < 3:
        return False
    # Reject leftover placeholder tokens
    if _LEFTOVER_PH_RE.search(dst_uz):
        return False
    # Reject untranslated copies for longer sentences
    if len(src_en.strip()) >= 20 and dst_uz.strip().lower() == src_en.strip().lower():
        return False
    # Reject extreme length distortion
    ratio = len(dst_uz) / max(len(src_en), 1)
    if ratio < 0.35 or ratio > 3.2:
        return False
    # Ensure all protected numeric/quoted literals survived translation
    return all(val in dst_uz for val in placeholders.values())


def _load_existing_keys(output_path: Path) -> set[str]:
    if not output_path.exists():
        return set()
    keys: set[str] = set()
    for line in output_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            keys.add(_record_key(json.loads(line)))
        except json.JSONDecodeError:
            continue
    return keys


def translate_with_nllb(
    records: list[dict],
    *,
    model_name: str = "facebook/nllb-200-distilled-600M",
    batch_size: int = 32,
    checkpoint_path: Path | None = None,
) -> list[dict]:
    """Batch-translate questions using free local Hugging Face NLLB model with optional checkpointing."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    done_keys = _load_existing_keys(checkpoint_path) if checkpoint_path else set()
    pending = [r for r in records if _record_key(r) not in done_keys]
    if not pending:
        print("All records already translated in checkpoint.")
        return []

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    model.eval()
    target_lang_id = tokenizer.convert_tokens_to_ids("uzn_Latn")

    translated: list[dict] = []
    with contextlib.ExitStack() as stack:
        out_file = None
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            out_file = stack.enter_context(checkpoint_path.open("a", encoding="utf-8"))

        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            masked_list = [mask_literals(r["question_en"]) for r in batch]
            texts = [m[0] for m in masked_list]

            inputs = tokenizer(
                texts, return_tensors="pt", padding=True, truncation=True, max_length=256
            ).to(device)
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    forced_bos_token_id=target_lang_id,
                    max_new_tokens=160,
                )
            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)

            for rec, (_, ph), raw_uz in zip(batch, masked_list, decoded, strict=True):
                uz = normalize_uzbek(unmask_literals(raw_uz, ph))
                if _check_quality(rec["question_en"], uz, ph):
                    row = {**rec, "question_uz": uz, "translation_backend": f"nllb:{model_name}"}
                    translated.append(row)
                    if out_file is not None:
                        out_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            if out_file is not None:
                out_file.flush()
            if (i // batch_size) % 5 == 0 or i + batch_size >= len(pending):
                print(f"[NLLB] Processed {min(i + batch_size, len(pending))}/{len(pending)} (kept {len(translated)})")
    return translated


def translate_with_api(
    records: list[dict],
    *,
    model_name: str | None = None,
    max_retries: int = 3,
    checkpoint_path: Path | None = None,
) -> list[dict]:
    """Translate questions using an OpenAI-compatible API endpoint with retry and checkpointing."""
    from openai import OpenAI

    load_dotenv()
    done_keys = _load_existing_keys(checkpoint_path) if checkpoint_path else set()
    pending = [r for r in records if _record_key(r) not in done_keys]
    if not pending:
        print("All records already translated in checkpoint.")
        return []

    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )
    model = model_name or os.getenv("TRANSLATION_MODEL", "gpt-4o-mini")
    translated: list[dict] = []
    with contextlib.ExitStack() as stack:
        out_file = None
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            out_file = stack.enter_context(checkpoint_path.open("a", encoding="utf-8"))

        for idx, rec in enumerate(pending, start=1):
            masked, ph = mask_literals(rec["question_en"])
            raw_uz = ""
            for attempt in range(max_retries):
                try:
                    resp = client.chat.completions.create(
                        model=model,
                        temperature=0.1,
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "Translate the English database question into natural Uzbek (Latin script). "
                                    "Preserve all __PH0__ style placeholders, SQL names, and numbers EXACTLY as written. "
                                    "Return only the Uzbek question."
                                ),
                            },
                            {"role": "user", "content": masked},
                        ],
                    )
                    raw_uz = (resp.choices[0].message.content or "").strip()
                    break
                except Exception as exc:
                    if attempt == max_retries - 1:
                        print(f"[API] Failed row {idx} after {max_retries} attempts: {exc}")
                    else:
                        time.sleep(2.0**attempt)

            uz = normalize_uzbek(unmask_literals(raw_uz, ph))
            if _check_quality(rec["question_en"], uz, ph):
                row = {**rec, "question_uz": uz, "translation_backend": f"api:{model}"}
                translated.append(row)
                if out_file is not None:
                    out_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_file.flush()
    return translated


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate filtered English questions to Uzbek.")
    parser.add_argument("--input", default="data/raw/source_filtered.jsonl")
    parser.add_argument("--output", default="data/raw/source_uz.jsonl")
    parser.add_argument("--backend", choices=["nllb", "api"], default="nllb")
    parser.add_argument("--nllb-model", default="facebook/nllb-200-distilled-600M")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--resume", action="store_true", help="Resume appending to existing output JSONL.")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not args.resume and output_path.exists():
        output_path.unlink()

    records = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    if args.backend == "nllb":
        out = translate_with_nllb(
            records,
            model_name=args.nllb_model,
            batch_size=args.batch_size,
            checkpoint_path=output_path,
        )
    else:
        out = translate_with_api(records, checkpoint_path=output_path)

    total_written = sum(1 for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip())
    print(f"Translated +{len(out)} rows (total {total_written}/{len(records)}) -> {output_path}")


if __name__ == "__main__":
    main()
