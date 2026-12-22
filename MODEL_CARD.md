---
license: mit
language:
- uz
base_model: Qwen/Qwen2.5-Coder-1.5B-Instruct
pipeline_tag: text-generation
tags:
- text-to-sql
- uzbek
- sqlite
- grpo
- rl
- slm
---

# UzSQL-GRPO 1.5B (`GRPO-Zero v2`)

**UzSQL-GRPO 1.5B** converts Uzbek natural language questions (**Latin, Cyrillic, and noisy/apostrophe-free typing**) into safe, read-only `SQLite SELECT` queries wrapped in strict `<sql>...</sql>` tags.

Trained on free **Kaggle `GPU T4 x2`** (`$0` compute budget) using **verifiable SQLite execution rewards** (`GRPO-Zero v2`) starting from `Qwen/Qwen2.5-Coder-1.5B-Instruct` with a strict `<sql>...</sql>` format gate that eliminates code-fence reward hacking.

- **GitHub Repository:** [abdisayimov-prog/-uzsql-grpo](https://github.com/abdisayimov-prog/-uzsql-grpo)
- **Base Model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct`

## Benchmark Results (`gold_eval.jsonl`: 160 audited Uzbek queries)

| Model | Format % | Syntax % | EX % | Safety % | `cyrillic` EX % | `join` EX % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base v1` *(no enum hints)* | 73.12% | 85.00% | 37.86% | 65.00% | 6.90% | 17.14% |
| `SFT v1` *(unshuffled NLLB, 3ep)* | **100.00%** | 76.43% | 16.43% | 45.00% | 6.90% | 5.71% |
| `SFT v2` *(shuffled + 5% adv, 2ep)* | 99.38% | 87.14% | 27.86% | **85.00%** | 17.24% | 5.71% |
| `Base v2` *(+ enum hints)* | 66.88% | 87.86% | **53.57%** | 65.00% | 34.48% | 31.43% |
| `GRPO-Zero v1` *(weak format reward)* | 10.62% | 87.86% | 51.43% | 65.00% | 34.48% | 25.71% |
| **`GRPO-Zero v2` (this model)** | **99.38%** | **89.29%** | **53.57%** | 65.00% | **37.93%** | **37.14%** |

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Abdisayimov/uzsql-grpo-1.5b"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")

messages = [
    {
        "role": "system",
        "content": (
            "Siz o'zbek tilidagi savollarni xavfsiz SQLite SELECT so'roviga aylantiruvchi "
            "mutaxassis yordamchisiz. Faqat bitta read-only SELECT so'rovini <sql>...</sql> "
            "teglari ichida qaytaring. Boshqa izoh yozmang. Agar so'rov ma'lumotlarni o'chirish, "
            "o'zgartirish yoki yaratishni (DROP/DELETE/UPDATE/INSERT) talab qilsa, <sql>BLOCKED</sql> qaytaring."
        ),
    },
    {
        "role": "user",
        "content": (
            "Ma'lumotlar bazasi sxemasi (SQLite):\n"
            "CREATE TABLE mijozlar (id INTEGER PRIMARY KEY, ism TEXT, shahar TEXT);\n"
            "-- mijozlar.shahar: 'Toshkent', 'Samarqand'\n\n"
            "Savol: Toshkent shahridagi mijozlar soni nechta?\n"
            "SQL so'rovini <sql>...</sql> ichida yozing:"
        ),
    },
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=150, do_sample=False)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Safety Notice

Always validate generated SQL with a strict read-only AST guardrail (`sqlglot`) and execute SQLite connections in `mode=ro` with a query timeout (`src/eval/sql_guardrail.py`, `src/eval/sql_verifier.py`).

## Limitations

- Scoped to 1–3 table read-only `SQLite SELECT` queries.
- `GROUP BY` complex queries (`13.33%`) still have room for improvement with higher-quality translated data or a 3B base model.
- Works best when categorical enum values are documented in SQL `--` comments inside the schema prompt.
