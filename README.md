# UzSQL-GRPO

> **O‘zbek tilidagi tabiiy savollarni (lotin, kirill, imlo xatolar bilan) xavfsiz, read-only `SQLite SELECT` so‘rovlariga aylantiruvchi kichik til modeli (`SLM`): QLoRA SFT + verifiable GRPO.**

## Arxitektura

```text
O'zbekcha savol + DB sxema
        │
        ▼
Normalizer (apostrof / whitespace)
        │
        ▼
UzSQL SLM (Qwen2.5-Coder-1.5B/3B: SFT + GRPO)
        │
        ▼
SQL Guardrail (AST / read-only SELECT allowlist)
        │
        ▼
SQLite Read-Only Execution (mode=ro, timeout 1s)
```

## Tezkor ishga tushirish

```bash
# 1. Kutubxonalarni o'rnatish
pip install -e ".[dev]"

# 2. Sintetik o'zbekcha biznes SQLite bazalarini yaratish
python -m src.data.build_business_dbs

# 3. Unit testlarni tekshirish
pytest

# 4. Smoke-eval (mock backend bilan pipeline tekshirish)
python -m src.eval.evaluate --model-backend mock --gold-path data/gold_eval.jsonl
```

## Pipeline bosqichlari

### 1. Dataset yig‘ish va o‘zbekchaga adaptatsiya
```bash
python -m src.data.fetch_source --max-samples 5000
python -m src.data.translate_uz --backend nllb      # yoki --backend api ($1-$2)
python -m src.data.prepare_splits
python -m src.data.push_dataset --repo-id YOUR_USER/uzsql-dataset
```

### 2. SFT Fine-Tuning (QLoRA)
```bash
# Bepul Kaggle GPU (2x T4) — 1.5B
python -m src.training.train_sft --config configs/sft_1p5b.yaml

# RunPod RTX 4090 — 3B
python -m src.training.train_sft --config configs/sft_3b.yaml
```

### 3. Adapter Merge & GRPO Post-Training
```bash
python -m src.training.export_model \
  --base-model Qwen/Qwen2.5-Coder-3B-Instruct \
  --adapter-path outputs/sft_qwen25_3b/adapter \
  --output-dir outputs/sft_qwen25_3b/merged

python -m src.training.train_grpo --config configs/grpo.yaml
```

### 4. Baholash (Evaluation)
| Model | Format % | Syntax Valid % | Execution Acc % | Safety Block % | Latency p95 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Base (`zero-shot`) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| SFT (`QLoRA`) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| SFT + GRPO | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

*(Training tugagach `reports/*.json` natijalari bilan to‘ldiriladi.)*

### 5. Web API & Demo
```bash
docker compose up --build
# yoki lokal:
uvicorn src.serving.api:app --reload
python -m src.serving.gradio_app
```

## Xavfsizlik
* `src/eval/sql_guardrail.py` — barcha DDL/DML (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ATTACH`, `PRAGMA`), ko‘p statement (`;`) va SQL izohlar (`--`, `/* */`) ni bloklaydi.
* `src/eval/sql_verifier.py` — SQLite bazasini faqat `mode=ro` URI bilan va `1.0s` timeout ostida ochadi.
