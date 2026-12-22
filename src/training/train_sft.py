"""QLoRA SFT training script with completion-only loss masking (Kaggle T4x2 & RTX 4090)."""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any

import yaml

from src.training.export_model import _disable_incompatible_torchao
from src.training.prompts import build_messages


def _load_yaml(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def build_completion_only_example(
    tokenizer: Any,
    schema_sql: str,
    question: str,
    target_sql: str,
    *,
    max_seq_length: int = 1024,
) -> dict[str, list[int]]:
    """Tokenize a single example with prompt tokens masked to ``-100`` in ``labels``.

    Loss is computed strictly on the assistant ``<sql>...</sql>`` completion tokens so the
    model focuses capacity on generating accurate SQL rather than memorizing DDL schemas.
    """
    prompt_msgs = build_messages(schema_sql, question)
    full_msgs = build_messages(schema_sql, question, target_sql=target_sql)

    prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

    # Truncate from the end if needed while keeping prompt boundary accurate
    if len(full_ids) > max_seq_length:
        full_ids = full_ids[:max_seq_length]

    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prompt_len + full_ids[prompt_len:]
    attention_mask = [1] * len(full_ids)
    return {
        "input_ids": full_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def _make_padding_collator(pad_token_id: int):
    """Pad variable-length sequences dynamically, masking padded labels with ``-100``."""
    import torch

    def collate(features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_token_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def train_sft(config_path: str) -> None:
    """Run 4-bit QLoRA supervised fine-tuning with completion-only loss masking."""
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    cfg = _load_yaml(config_path)
    model_name = cfg["model_name"]
    q_cfg = cfg["quantization"]
    lora_cfg = cfg["lora"]
    tr_cfg = cfg["training"]
    data_cfg = cfg["data"]
    max_seq_length = int(data_cfg["max_seq_length"])

    compute_dtype = torch.bfloat16 if q_cfg["bnb_4bit_compute_dtype"] == "bfloat16" else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=q_cfg["load_in_4bit"],
        bnb_4bit_quant_type=q_cfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=q_cfg["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=compute_dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=compute_dtype,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    _disable_incompatible_torchao()
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    raw_ds = load_dataset(
        "json",
        data_files={"train": data_cfg["train_path"], "validation": data_cfg["val_path"]},
    )

    def _tokenize_row(row: dict[str, Any]) -> dict[str, list[int]]:
        return build_completion_only_example(
            tokenizer,
            row["context"],
            row["question"],
            row["sql"],
            max_seq_length=max_seq_length,
        )

    tokenized_ds = raw_ds.map(_tokenize_row, remove_columns=raw_ds["train"].column_names)
    # Drop any row where completion got fully truncated away
    tokenized_ds = tokenized_ds.filter(lambda row: any(lbl != -100 for lbl in row["labels"]))

    train_lens = [len(r["input_ids"]) for r in tokenized_ds["train"]]
    adv_train = sum(1 for r in raw_ds["train"] if r.get("is_adversarial", False))
    print(
        f"Prepared SFT splits: train={len(tokenized_ds['train'])} (adv={adv_train}), "
        f"val={len(tokenized_ds['validation'])}, "
        f"avg_len={sum(train_lens) / max(len(train_lens), 1):.1f}, "
        f"max_len={max(train_lens) if train_lens else 0}"
    )

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    warmup_kwargs = (
        {"warmup_ratio": tr_cfg["warmup_ratio"]}
        if "warmup_ratio" in ta_params
        else {"warmup_steps": float(tr_cfg["warmup_ratio"])}
    )

    train_args = TrainingArguments(
        output_dir=str(output_dir),
        run_name=cfg["run_name"],
        num_train_epochs=tr_cfg["num_train_epochs"],
        per_device_train_batch_size=tr_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=tr_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=tr_cfg["gradient_accumulation_steps"],
        learning_rate=float(tr_cfg["learning_rate"]),
        lr_scheduler_type=tr_cfg["lr_scheduler_type"],
        **warmup_kwargs,
        weight_decay=tr_cfg["weight_decay"],
        logging_steps=tr_cfg["logging_steps"],
        eval_strategy="steps",
        eval_steps=tr_cfg["eval_steps"],
        save_strategy="steps",
        save_steps=tr_cfg["save_steps"],
        save_total_limit=tr_cfg["save_total_limit"],
        fp16=tr_cfg["fp16"],
        bf16=tr_cfg["bf16"],
        gradient_checkpointing=tr_cfg["gradient_checkpointing"],
        seed=tr_cfg["seed"],
        report_to=tr_cfg["report_to"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        data_collator=_make_padding_collator(tokenizer.pad_token_id),
    )
    trainer.train()
    adapter_dir = output_dir / "adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Saved best SFT LoRA adapter to {adapter_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QLoRA SFT training from YAML config.")
    parser.add_argument("--config", default="configs/sft_1p5b.yaml")
    args = parser.parse_args()
    train_sft(args.config)


if __name__ == "__main__":
    main()
