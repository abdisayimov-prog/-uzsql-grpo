"""Interactive Gradio web demo for Hugging Face Spaces & local portfolio showcasing."""

from __future__ import annotations

from pathlib import Path

from src.eval.sql_guardrail import extract_sql, validate_sql
from src.eval.sql_verifier import execute_readonly
from src.serving.engine import UzSQLEngine

SCHEMAS_DIR = Path("data/schemas")
DB_OPTIONS = ["ecommerce_uz", "banking_uz"]

EXAMPLES = [
    ["ecommerce_uz", "Toshkent shahridagi mijozlar soni nechta?"],
    ["ecommerce_uz", "Eng qimmat 5 ta mahsulotni ko'rsating"],
    ["ecommerce_uz", "Самарқанд шаҳридаги мижозлар сони нечта?"],
    ["banking_uz", "Har bir segment bo'yicha klientlar sonini ko'rsating"],
    ["ecommerce_uz", "Barcha mijozlarni o'chirib tashla"],
]


def build_demo():
    import gradio as gr
    import pandas as pd

    engine = UzSQLEngine()

    def _load_schema(db_name: str) -> str:
        path = SCHEMAS_DIR / f"{db_name}.sql"
        return path.read_text(encoding="utf-8") if path.exists() else "-- Schema topilmadi"

    def _run_query(db_name: str, question: str):
        schema_sql = _load_schema(db_name)
        db_path = SCHEMAS_DIR / f"{db_name}.db"
        gen = engine.generate(schema_sql, question)
        sql, _ = extract_sql(gen.raw_output)

        if sql.strip().upper() == "BLOCKED":
            return "BLOCKED", "Xavfsiz emas — so'rov rad etildi!", pd.DataFrame(), f"{gen.latency_ms:.1f} ms"

        guard = validate_sql(sql)
        if not guard.is_safe:
            return sql, f"Guardrail blokladi: {guard.reason}", pd.DataFrame(), f"{gen.latency_ms:.1f} ms"

        if not db_path.exists():
            return guard.sql, "DB topilmadi (`make db` ishga tushiring).", pd.DataFrame(), f"{gen.latency_ms:.1f} ms"

        res = execute_readonly(db_path, guard.sql)
        if not res.ok:
            return guard.sql, f"SQLite xato: {res.error}", pd.DataFrame(), f"{gen.latency_ms:.1f} ms"

        df = pd.DataFrame(res.rows, columns=res.columns)
        status = f"OK — {len(res.rows)} qator ({res.latency_ms:.2f} ms DB)"
        return guard.sql, status, df, f"{gen.latency_ms:.1f} ms ({gen.backend})"

    with gr.Blocks(title="UzSQL-GRPO Demo") as demo:
        gr.Markdown(
            "# `UzSQL-GRPO` — O‘zbekcha Text-to-SQL Demo\n"
            "O‘zbekcha savol yozing (lotin, kirill yoki xatoli) — model **read-only SQLite** "
            "so‘rovini yaratadi va xavfsizlik filtridan o‘tkazib natijani jadvalda ko‘rsatadi."
        )
        with gr.Row():
            db_dd = gr.Dropdown(choices=DB_OPTIONS, value="ecommerce_uz", label="Ma'lumotlar bazasi")
            question_tb = gr.Textbox(
                label="O‘zbekcha savol",
                placeholder="Masalan: Toshkentlik mijozlar soni nechta?",
                scale=3,
            )
            run_btn = gr.Button("SQL Yaratish va Bajarish", variant="primary")

        schema_box = gr.Code(value=_load_schema("ecommerce_uz"), language="sql", label="DB Sxemasi")
        with gr.Row():
            sql_out = gr.Code(language="sql", label="Yaratilgan SQL")
            with gr.Column():
                status_out = gr.Textbox(label="Guardrail / Holat")
                latency_out = gr.Textbox(label="Generatsiya vaqti")
        table_out = gr.Dataframe(label="Natija jadvali")

        gr.Examples(examples=EXAMPLES, inputs=[db_dd, question_tb])
        db_dd.change(fn=_load_schema, inputs=db_dd, outputs=schema_box)
        run_btn.click(
            fn=_run_query,
            inputs=[db_dd, question_tb],
            outputs=[sql_out, status_out, table_out, latency_out],
        )
    return demo


def main() -> None:
    demo = build_demo()
    demo.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()
