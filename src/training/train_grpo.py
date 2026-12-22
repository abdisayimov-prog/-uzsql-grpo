"""GRPO verifiable RL post-training script starting from an SFT checkpoint."""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any

import yaml

from src.training.export_model import _disable_incompatible_torchao
from src.training.prompts import build_messages
from src.training.rewards import RewardWeights, make_grpo_reward_func


def train_grpo(config_path: str) -> None:
    """Run TRL GRPOTrainer with real read-only SQLite execution rewards."""
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, BitsAndBytesConfig
    from trl import GRPOConfig, GRPOTrainer

    _disable_incompatible_torchao()

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    model_path = cfg["base_sft_model"]
    r_cfg = cfg["rewards"]
    tr_cfg = cfg["training"]

    weights = RewardWeights(
        format_reward=r_cfg["format_reward"],
        format_penalty=r_cfg.get("format_penalty", 0.0),
        require_strict_format=bool(r_cfg.get("require_strict_format", False)),
        syntax_reward=r_cfg["syntax_reward"],
        execution_reward=r_cfg["execution_reward"],
        safety_penalty=r_cfg["safety_penalty"],
        length_penalty=r_cfg["length_penalty"],
        max_expected_chars=r_cfg.get("max_expected_chars", 800),
        max_expected_tokens=r_cfg.get("max_expected_tokens"),
        sql_timeout_sec=r_cfg["sql_timeout_sec"],
    )

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    reward_fn = make_grpo_reward_func(weights, tokenizer=tokenizer)

    ds = load_dataset("json", data_files={"train": cfg["data"]["train_path"]})["train"]

    def _to_prompt(row: dict[str, Any]) -> dict[str, Any]:
        msgs = build_messages(row["context"], row["question"])
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return {
            "prompt": prompt,
            "db_path": row["db_path"],
            "gold_sql": row["gold_sql"],
            "is_adversarial": bool(row.get("is_adversarial", False)),
        }

    ds = ds.map(_to_prompt)

    dtype = torch.bfloat16 if tr_cfg["bf16"] else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )

    grpo_params = inspect.signature(GRPOConfig.__init__).parameters
    grpo_kwargs: dict[str, Any] = {
        "output_dir": cfg["output_dir"],
        "run_name": cfg["run_name"],
        "num_generations": tr_cfg["num_generations"],
        "max_completion_length": tr_cfg["max_completion_length"],
        "per_device_train_batch_size": tr_cfg["per_device_train_batch_size"],
        "gradient_accumulation_steps": tr_cfg["gradient_accumulation_steps"],
        "learning_rate": float(tr_cfg["learning_rate"]),
        "beta": float(tr_cfg["beta"]),
        "max_steps": tr_cfg["max_steps"],
        "logging_steps": tr_cfg["logging_steps"],
        "save_steps": tr_cfg["save_steps"],
        "bf16": tr_cfg["bf16"],
        "fp16": tr_cfg["fp16"],
        "gradient_checkpointing": tr_cfg["gradient_checkpointing"],
        "seed": tr_cfg["seed"],
        "report_to": tr_cfg["report_to"],
        "model_init_kwargs": {"quantization_config": bnb_config, "device_map": "auto", "dtype": dtype},
    }
    if "max_prompt_length" in grpo_params:
        grpo_kwargs["max_prompt_length"] = tr_cfg["max_prompt_length"]
    grpo_args = GRPOConfig(**grpo_kwargs)

    trainer = GRPOTrainer(
        model=model_path,
        processing_class=tokenizer,
        reward_funcs=[reward_fn],
        args=grpo_args,
        train_dataset=ds,
        peft_config=peft_config,
    )
    trainer.train()
    adapter_dir = Path(cfg["output_dir"]) / "adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Saved GRPO adapter to {adapter_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run verifiable SQLite GRPO post-training.")
    parser.add_argument("--config", default="configs/grpo_1p5b.yaml")
    args = parser.parse_args()
    train_grpo(args.config)


if __name__ == "__main__":
    main()
