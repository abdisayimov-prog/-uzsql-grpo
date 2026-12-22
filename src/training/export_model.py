"""Merge LoRA adapter back into base model for deployment, GRPO, or GGUF export."""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path


def _disable_incompatible_torchao() -> None:
    """Guard against Kaggle's preinstalled torchao < 0.16 breaking PEFT adapter loading."""
    try:
        import peft.import_utils as piu
    except Exception:
        return
    try:
        piu.is_torchao_available()
    except ImportError:
        piu.is_torchao_available = lambda: False
        with contextlib.suppress(Exception):
            import peft.tuners.lora.torchao as plt_ao

            plt_ao.is_torchao_available = lambda: False


def merge_adapter(base_model: str, adapter_path: str, output_dir: str) -> None:
    """Load base model + PEFT LoRA adapter, merge weights, and save standalone model."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _disable_incompatible_torchao()

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.float16,
        device_map="cpu",
    )
    merged = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()
    merged.save_pretrained(str(out), safe_serialization=True)
    tokenizer.save_pretrained(str(out))
    print(f"Merged model saved to {out}")
    print(
        "Tip: To convert to GGUF Q4_K_M for free HF Spaces CPU hosting:\n"
        f"  python llama.cpp/convert_hf_to_gguf.py {out} --outfile {out}/model-f16.gguf\n"
        f"  ./llama-quantize {out}/model-f16.gguf {out}/model-q4_k_m.gguf Q4_K_M"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge PEFT LoRA adapter into base model.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    merge_adapter(args.base_model, args.adapter_path, args.output_dir)


if __name__ == "__main__":
    main()
