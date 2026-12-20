"""Push processed Uzbek Text-to-SQL splits to Hugging Face Hub."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Upload processed JSONL splits to Hugging Face Hub.")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--repo-id", required=True, help="e.g. username/uzsql-dataset")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    from datasets import DatasetDict, load_dataset

    data_dir = Path(args.data_dir)
    data_files = {
        split: str(data_dir / f"{split}.jsonl")
        for split in ("train", "val", "test")
        if (data_dir / f"{split}.jsonl").exists()
    }
    if not data_files:
        raise FileNotFoundError(f"No split JSONL files found in {data_dir}")

    ds: DatasetDict = load_dataset("json", data_files=data_files)
    ds.push_to_hub(args.repo_id, token=os.getenv("HF_TOKEN"), private=args.private)
    print(f"Pushed dataset {list(data_files.keys())} to https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
