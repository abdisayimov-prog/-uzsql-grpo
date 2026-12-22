---
title: UzSQL-GRPO Demo
emoji: "🗄️"
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.20.0
app_file: app.py
pinned: false
license: mit
---

# UzSQL-GRPO — O‘zbekcha Text-to-SQL Live Demo

O‘zbek tilidagi tabiiy savollarni (**lotin, kirill, imlo xatolar bilan**) xavfsiz, read-only `SQLite SELECT` so‘rovlariga aylantiruvchi jonli demo.

- **Model:** [Abdisayimov/uzsql-grpo-1.5b](https://huggingface.co/Abdisayimov/uzsql-grpo-1.5b) (`GRPO-Zero v2`, `Qwen2.5-Coder-1.5B-Instruct`)
- **GitHub:** [abdisayimov-prog/-uzsql-grpo](https://github.com/abdisayimov-prog/-uzsql-grpo)
- **Xavfsizlik:** `sqlglot` AST allowlist (faqat bitta `SELECT`/`WITH`/`UNION`) + SQLite `mode=ro` + `1.0s` timeout.
