# UzSQL-GRPO

> **O‘zbek tilidagi tabiiy savollarni (lotin, kirill, imlo xatolar bilan) xavfsiz, read-only `SQLite SELECT` so‘rovlariga aylantiruvchi kichik til modeli (`SLM`): QLoRA SFT + verifiable SQLite GRPO.**

[![CI](https://github.com/abdisayimov-prog/-uzsql-grpo/actions/workflows/ci.yml/badge.svg)](https://github.com/abdisayimov-prog/-uzsql-grpo/actions/workflows/ci.yml)
[![Hugging Face Model](https://img.shields.io/badge/🤗%20Model-Abdisayimov%2Fuzsql--grpo--1.5b-yellow)](https://huggingface.co/Abdisayimov/uzsql-grpo-1.5b)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abdisayimov-prog/-uzsql-grpo/blob/main/notebooks/04_live_demo.ipynb)

---

## Arxitektura

```text
O'zbekcha savol + DB sxema (+ kategorik qiymatlar izohi)
        │
        ▼
Normalizer (apostrof / whitespace)
        │
        ▼
UzSQL SLM (Qwen2.5-Coder-1.5B-Instruct: Base / SFT / GRPO-Zero)
        │
        ▼
SQL Guardrail (AST / read-only SELECT allowlist, injection & comment block)
        │
        ▼
SQLite Read-Only Execution (mode=ro, progress_handler timeout 1.0s)
```

---

## Haqiqiy Baholash Natijalari (`gold_eval.jsonl`: 160 namuna)

Barcha tajribalar **bepul Kaggle `GPU T4 x2`** da (`$0` byudjet), **140 oddiy + 20 adversarial** qo‘lda audit qilingan o‘zbekcha savollarda (`80 ecommerce_uz` + `80 banking_uz`) o‘tkazilgan (`reports/*.json`).

### 1. Asosiy taqqoslash jadvali (Ablation)

| Model | Variant | Format % | Syntax % | EX % | Safety % | Latency `p50` | Latency `p95` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base v1` | Zero-shot, enum izohsiz | 73.12% | 85.00% | 37.86% | 65.00% | 1307.7 ms | 3960.1 ms |
| `SFT v1` | Unshuffled NLLB (3ep, `lr=2e-4`) | **100.00%** | 76.43% | 16.43% | 45.00% | 2855.1 ms | 5279.6 ms |
| `SFT v2` | Shuffled + 5% generic adv (2ep, `lr=8e-5`) | 99.38% | 87.14% | 27.86% | **85.00%** | 1785.2 ms | 6642.8 ms |
| `Base v2` | Zero-shot + schema enum izohlar | 66.88% | 87.86% | **53.57%** | 65.00% | 1345.9 ms | 4292.2 ms |
| `GRPO-Zero v1` | Direct RL (100 step, `format_reward=0.2`) | 10.62% | 87.86% | 51.43% | 65.00% | **1104.0 ms** | **3731.7 ms** |
| **`GRPO-Zero v2`** | **Direct RL + strict `<sql>` gate** | **99.38%** | **89.29%** | **53.57%** | 65.00% | 1438.4 ms | 5177.7 ms |

### 2. Skript va murakkablik kesimi (`EX %`)

| Model | `latin` | `cyrillic` | `noisy` | `single` | `aggregate` | `group_by` | `join` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base v1` | 47.78% | 6.90% | 38.10% | 51.92% | 56.52% | **23.33%** | 17.14% |
| `SFT v1` | 22.22% | 6.90% | 4.76% | 28.85% | 26.09% | 0.00% | 5.71% |
| `SFT v2` | 32.22% | 17.24% | 23.81% | 50.00% | 47.83% | 0.00% | 5.71% |
| `Base v2` | **61.11%** | 34.48% | **47.62%** | **76.92%** | 78.26% | 20.00% | 31.43% |
| `GRPO-Zero v1` | 58.89% | 34.48% | 42.86% | 75.00% | **82.61%** | 16.67% | 25.71% |
| **`GRPO-Zero v2`** | 60.00% | **37.93%** | **47.62%** | **76.92%** | 78.26% | 13.33% | **37.14%** |

### 3. Tezlik va narx benchmark (`Tesla T4`, FP16 — `reports/latency_grpo_zero_1p5b.json`)

| Metrika | Qiymat |
| :--- | ---: |
| `latency_mean_ms` | 1473.9 ms |
| `latency_p50_ms` / `latency_p95_ms` | 1237.0 ms / 2792.4 ms |
| `throughput_req_per_sec` | 0.68 req/s |
| `approx_out_tok_per_sec` | 13.23 tok/s |
| O‘qitish GPU xarajati | **$0.00** (Kaggle `T4 x2` free tier) |

---

## Asosiy Muhandislik Xulosalari

1. **Schema enum hints juda katta ta’sir berdi:** DDL’ga `-- Kategorik ustun qiymatlari:` izohini qo‘shish zero-shot `Base` modelni **`37.86% → 53.57%`** (+15.71%) va o‘zbekcha `cyrillic` aniqligini **`6.90% → 34.48%`** (5×!) oshirdi — model `'Tashkent'`/`"done"` o‘rniga haqiqiy DB qiymatlarini (`'Toshkent'`/`'yetkazilgan'`) ko‘rdi.
2. **Shovqinli NLLB SFT salbiy transfer berdi:** `b-mc2/sql-create-context` boshida Spider ko‘p bo‘lgani (`27.1%` keraksiz `T1 JOIN T2`), NLLB’ning ayrim g‘aliz tarjimalari va SFT paytida enum izohlari bo‘lmagani sababli `SFT v1` (`16.43%`) va `SFT v2` (`27.86%`) pretrained SQL qobiliyatini pasaytirdi. Shu bilan birga, `fetch_source` shuffle + `2 epoch` + `lr=8e-5` tuzatishi `SFT v1 → v2` ni **`+11.43% EX`**, **`+10.71% Syntax`**, va **`2.6×` tezroq** qildi.
3. **Generic adversarial misollar xavfsizlikni keskin oshirdi:** `train.jsonl` ga `gold_eval` dan butunlay ajratilgan jadvallarda (`users`, `invoices`, `employees`...) 5% `<sql>BLOCKED</sql>` misollar qo‘shish `Safety Block %` ni **`45% → 85%`** ga chiqardi.
4. **RL reward hacking va yechimi (`GRPO-Zero v1 → v2`):** `v1` da `format_reward = 0.2` kichik bo‘lgani uchun model `<sql>...</sql>` o‘rniga o‘zining tabiiy ```` ```sql ... ``` ```` uslubiga o‘tib ketdi (`Format %: 10.62%`). [rewards.py](src/training/rewards.py) ga **strict `<sql>` format gate** (`require_strict_format: true`, `format_reward: 0.5`, `format_penalty: -0.3`) qo‘shilgach:
   - **`Format %`: `10.62% → 99.38%`** (+88.76%!)
   - **`Syntax Valid %`: `87.86% → 89.29%`** (eng yuqori!)
   - **`cyrillic` EX %: `34.48% → 37.93%`** (eng yuqori, `Base v1` dan **5.5×**!)
   - **`join` EX %: `25.71% → 37.14%`** (eng yuqori, `Base v2` dan **+5.71%**!)
   - **`EX %`: `51.43% → 53.57%`** (`Base v2` darajasi to‘liq saqlandi, `SFT v2` dan **~2×** yuqori!).

### Keyingi yaxshilanishlar
- `GRPO` reward’ida `<sql>...</sql>` uchun qat'iyroq bonus/jarima (`format_reward: 0.5`) va `group_by`/`join` og‘irligini oshirish.
- NLLB-600M o‘rniga sifatli o‘zbekcha LLM tarjimasi va enum izohlari bilan boyitilgan SFT dataset.
- Modelni **GGUF `Q4_K_M`** formatiga o‘tkazib, **Hugging Face Spaces (CPU)** da bepul jonli demo chiqarish.

---

## Tezkor ishga tushirish

```bash
# 1. Kutubxonalarni o'rnatish
pip install -e ".[dev]"

# 2. Sintetik o'zbekcha biznes SQLite bazalarini yaratish
python -m src.data.build_business_dbs

# 3. Unit testlarni tekshirish (23 test)
python -m unittest discover -s tests -v

# 4. Smoke-eval (mock backend bilan pipeline tekshirish)
python -m src.eval.evaluate --model-backend mock --gold-path data/gold_eval.jsonl
```

## Pipeline bosqichlari

```bash
# 1. Dataset yig'ish, NLLB tarjima, leakage-free split va GRPO DBlar
python -m src.data.fetch_source --max-samples 5000 --seed 42
python -m src.data.translate_uz --backend nllb --batch-size 32 --resume
python -m src.data.prepare_splits
python -m src.data.build_grpo_dbs --max-samples 1200 --adversarial-count 40

# 2. Completion-only QLoRA SFT (1.5B, Kaggle T4x2)
python -m src.training.train_sft --config configs/sft_1p5b.yaml

# 3. Verifiable SQLite GRPO-Zero v2 (strict <sql> gate, 1.5B, Kaggle T4x2)
python -m src.training.train_grpo --config configs/grpo_zero_v2_1p5b.yaml

# 4. Merge, baholash va latency benchmark
python -m src.training.export_model \
  --base-model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --adapter-path outputs/grpo_zero_v2_qwen25_1p5b/adapter \
  --output-dir outputs/grpo_zero_v2_qwen25_1p5b/merged

python -m src.eval.evaluate \
  --model-backend transformers \
  --model-path outputs/grpo_zero_v2_qwen25_1p5b/merged \
  --gold-path data/gold_eval.jsonl \
  --report-path reports/grpo_zero_v2.json \
  --predictions-path reports/grpo_zero_v2_predictions.jsonl

python -m src.eval.benchmark_latency \
  --model-backend transformers \
  --model-path outputs/grpo_zero_qwen25_1p5b/merged \
  --output reports/latency_grpo_zero_1p5b.json
```

## Web API & Demo

```bash
docker compose up --build
# yoki lokal:
uvicorn src.serving.api:app --reload
python -m src.serving.gradio_app
```

## Xavfsizlik
* `src/eval/sql_guardrail.py` — barcha DDL/DML (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ATTACH`, `PRAGMA`, `LOAD_EXTENSION`), ko‘p statement (`;`) va SQL izohlar (`--`, `/* */`, `*/`) ni bloklaydi; `sqlglot` AST tekshiruvidan foydalanadi (`TokenError` himoyasi bilan).
* `src/eval/sql_verifier.py` — SQLite bazasini faqat `mode=ro` URI bilan va `1.0s` `progress_handler` timeout ostida ochadi.
