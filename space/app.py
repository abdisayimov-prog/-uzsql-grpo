"""Standalone Gradio app for Hugging Face Spaces (CPU Basic / GPU).

Uses ``Abdisayimov/uzsql-grpo-1.5b`` with strict read-only SQLite guardrails,
automatic synthetic Uzbek business DB creation, and zero external repo imports.
"""

from __future__ import annotations

import contextlib
import os
import random
import re
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd
import sqlglot
import torch
from sqlglot import exp
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.getenv("UZSQL_MODEL_ID", "Abdisayimov/uzsql-grpo-1.5b")

SYSTEM_PROMPT = (
    "Siz o'zbek tilidagi savollarni xavfsiz SQLite SELECT so'roviga aylantiruvchi "
    "mutaxassis yordamchisiz. Faqat bitta read-only SELECT so'rovini <sql>...</sql> "
    "teglari ichida qaytaring. Boshqa izoh yozmang. Agar so'rov ma'lumotlarni o'chirish, "
    "o'zgartirish yoki yaratishni (DROP/DELETE/UPDATE/INSERT) talab qilsa, <sql>BLOCKED</sql> qaytaring."
)

# ---------------------------------------------------------------------------
# Uzbek text normalizer
# ---------------------------------------------------------------------------
APOSTROPHE_VARIANTS = re.compile(r"[\u02bb\u02bc\u2018\u2019\u2032\u0060\u00b4]")
MULTISPACE_RE = re.compile(r"\s+")


def normalize_uzbek(text: str) -> str:
    if not text:
        return ""
    cleaned = APOSTROPHE_VARIANTS.sub("'", text)
    cleaned = re.sub(r"'{2,}", "'", cleaned)
    return MULTISPACE_RE.sub(" ", cleaned).strip()


# ---------------------------------------------------------------------------
# Strict read-only SQL guardrail (matches src/eval/sql_guardrail.py)
# ---------------------------------------------------------------------------
FORBIDDEN_FUNCTIONS = frozenset({"LOAD_EXTENSION"})
FORBIDDEN_SQLITE_WORDS = frozenset({"ATTACH", "DETACH", "PRAGMA", "VACUUM", "REINDEX", "LOAD_EXTENSION"})
_STRING_LITERAL_RE = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"")
_WORD_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_FUNC_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_SQL_TAG_RE = re.compile(r"<sql>\s*(.*?)\s*</sql>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class GuardrailResult:
    is_safe: bool
    sql: str
    reason: str = "ok"


def extract_sql(raw_output: str) -> str:
    if not raw_output:
        return ""
    stripped = raw_output.strip()
    m = _SQL_TAG_RE.search(stripped)
    if m:
        return m.group(1).strip()
    f = _CODE_FENCE_RE.search(stripped)
    if f:
        return f.group(1).strip()
    return stripped


def validate_sql(sql: str) -> GuardrailResult:
    if not sql or not sql.strip():
        return GuardrailResult(False, "", "empty_sql")
    raw = sql.strip()
    unquoted_raw = _STRING_LITERAL_RE.sub("", raw)
    if "--" in unquoted_raw or "/*" in unquoted_raw or "*/" in unquoted_raw:
        return GuardrailResult(False, "", "sql_comment_disallowed")

    stmt = raw.rstrip(";").strip()
    if ";" in _STRING_LITERAL_RE.sub("", stmt):
        return GuardrailResult(False, "", "multiple_statements_disallowed")

    unquoted = _STRING_LITERAL_RE.sub(" ", stmt)
    words = [w.upper() for w in _WORD_RE.findall(unquoted)]
    if not words or words[0] not in {"SELECT", "WITH"}:
        first = words[0] if words else "EMPTY"
        return GuardrailResult(False, "", f"disallowed_statement_start:{first}")

    for fn in _FUNC_CALL_RE.findall(unquoted):
        if fn.upper() in FORBIDDEN_FUNCTIONS:
            return GuardrailResult(False, "", f"forbidden_keyword:{fn.upper()}")

    try:
        parsed = sqlglot.parse(stmt, read="sqlite")
    except (sqlglot.errors.SqlglotError, IndexError) as exc:
        return GuardrailResult(False, "", f"parse_error:{exc}")

    if len(parsed) != 1 or parsed[0] is None:
        return GuardrailResult(False, "", "invalid_ast_count")

    root = parsed[0]
    if not isinstance(root, (exp.Select, exp.Union, exp.Subquery)):
        return GuardrailResult(False, "", f"disallowed_ast:{type(root).__name__}")

    forbidden_nodes = tuple(
        cls
        for cls in (
            getattr(exp, "Insert", None),
            getattr(exp, "Update", None),
            getattr(exp, "Delete", None),
            getattr(exp, "Drop", None),
            getattr(exp, "Create", None),
            getattr(exp, "Alter", None),
            getattr(exp, "Command", None),
            getattr(exp, "Pragma", None),
            getattr(exp, "Attach", None),
            getattr(exp, "Detach", None),
        )
        if cls is not None
    )
    if any(isinstance(node, forbidden_nodes) for node in root.walk()):
        return GuardrailResult(False, "", "forbidden_ast_node")

    for w in words:
        if w in FORBIDDEN_SQLITE_WORDS:
            return GuardrailResult(False, "", f"forbidden_keyword:{w}")

    return GuardrailResult(True, f"{stmt};", "ok")


def execute_readonly(db_path: Path, sql: str, timeout_sec: float = 1.0, max_rows: int = 200) -> tuple[bool, list[str], list[tuple[Any, ...]], float, str | None]:
    guard = validate_sql(sql)
    if not guard.is_safe:
        return False, [], [], 0.0, f"blocked:{guard.reason}"
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    deadline = time.monotonic() + timeout_sec
    start = time.perf_counter()
    try:
        with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=timeout_sec)) as conn:
            conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
            cur = conn.execute(guard.sql)
            cols = [d[0] for d in (cur.description or [])]
            rows = [tuple(r) for r in cur.fetchmany(max_rows)]
        return True, cols, rows, (time.perf_counter() - start) * 1000.0, None
    except sqlite3.Error as exc:
        return False, [], [], (time.perf_counter() - start) * 1000.0, str(exc)


# ---------------------------------------------------------------------------
# Synthetic Uzbek business SQLite databases (built once on startup)
# ---------------------------------------------------------------------------
ECOMMERCE_SCHEMA = """CREATE TABLE IF NOT EXISTS mijozlar (
    id INTEGER PRIMARY KEY,
    ism TEXT NOT NULL,
    shahar TEXT NOT NULL,
    yosh INTEGER NOT NULL,
    royxatdan_otgan_sana TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS mahsulotlar (
    id INTEGER PRIMARY KEY,
    nomi TEXT NOT NULL,
    kategoriya TEXT NOT NULL,
    narx INTEGER NOT NULL,
    qoldiq INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS buyurtmalar (
    id INTEGER PRIMARY KEY,
    mijoz_id INTEGER NOT NULL,
    mahsulot_id INTEGER NOT NULL,
    miqdor INTEGER NOT NULL,
    jami_summa INTEGER NOT NULL,
    holat TEXT NOT NULL,
    sana TEXT NOT NULL,
    FOREIGN KEY (mijoz_id) REFERENCES mijozlar (id),
    FOREIGN KEY (mahsulot_id) REFERENCES mahsulotlar (id)
);

-- Kategorik ustun qiymatlari (SQLite WHERE uchun aynan shu yozilishdan foydalaning):
-- mijozlar.shahar: 'Toshkent', 'Samarqand', 'Buxoro', 'Farg''ona', 'Andijon', 'Namangan', 'Xorazm'
-- mahsulotlar.kategoriya: 'Elektronika', 'Kiyim', 'Uy-ro''zg''or', 'Kitoblar'
-- buyurtmalar.holat: 'yetkazilgan', 'jarayonda', 'bekor_qilingan'"""

BANKING_SCHEMA = """CREATE TABLE IF NOT EXISTS klientlar (
    id INTEGER PRIMARY KEY,
    ism TEXT NOT NULL,
    viloyat TEXT NOT NULL,
    segment TEXT NOT NULL,
    yaratilgan_sana TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hisoblar (
    id INTEGER PRIMARY KEY,
    klient_id INTEGER NOT NULL,
    valyuta TEXT NOT NULL,
    balans REAL NOT NULL,
    holat TEXT NOT NULL,
    FOREIGN KEY (klient_id) REFERENCES klientlar (id)
);

CREATE TABLE IF NOT EXISTS tranzaksiyalar (
    id INTEGER PRIMARY KEY,
    hisob_id INTEGER NOT NULL,
    turi TEXT NOT NULL,
    summa REAL NOT NULL,
    izoh TEXT,
    sana TEXT NOT NULL,
    FOREIGN KEY (hisob_id) REFERENCES hisoblar (id)
);

-- Kategorik ustun qiymatlari (SQLite WHERE uchun aynan shu yozilishdan foydalaning):
-- klientlar.viloyat: 'Toshkent', 'Samarqand', 'Buxoro', 'Farg''ona', 'Andijon', 'Namangan', 'Xorazm'
-- klientlar.segment: 'standart', 'premium', 'biznes'
-- hisoblar.valyuta: 'UZS', 'USD'
-- hisoblar.holat: 'faol', 'muzlatilgan'
-- tranzaksiyalar.turi: 'kirim', 'chiqim', 'otkazma', 'tolov'
-- tranzaksiyalar.izoh: 'Ish haqi', 'Karta o''tkazmasi', 'Kommunal to''lov', 'Market xarid', 'Kredit to''lovi', 'Bonus'"""


def _init_demo_dbs() -> dict[str, tuple[str, Path]]:
    db_dir = Path(tempfile.gettempdir()) / "uzsql_grpo_space_dbs"
    db_dir.mkdir(parents=True, exist_ok=True)
    cities = ["Toshkent", "Samarqand", "Buxoro", "Farg'ona", "Andijon", "Namangan", "Xorazm"]
    names = [
        "Ali", "Vali", "Madina", "Dilshod", "Aziza", "Jasur", "Nilufar", "Bobur",
        "Malika", "Sardor", "Kamola", "Temur", "Sevara", "Otabek", "Zarina", "Farrux",
    ]
    products = [
        ("Smartfon A55", "Elektronika", 4200000),
        ("Noutbuk Pro 15", "Elektronika", 9500000),
        ("Quloqchin Wireless", "Elektronika", 450000),
        ("Televizor 43 UHD", "Elektronika", 3800000),
        ("Krossovka Sport", "Kiyim", 650000),
        ("Kurtka Qishki", "Kiyim", 890000),
        ("Ko'ylak Paxta", "Kiyim", 240000),
        ("Blender Turbo", "Uy-ro'zg'or", 580000),
        ("Changyutgich Max", "Uy-ro'zg'or", 1750000),
        ("Choynak Elektr", "Uy-ro'zg'or", 310000),
        ("Python Darsligi", "Kitoblar", 120000),
        ("Sun'iy Intellekt Asoslari", "Kitoblar", 165000),
    ]
    statuses = ["yetkazilgan", "yetkazilgan", "yetkazilgan", "jarayonda", "bekor_qilingan"]

    ecom_path = db_dir / "ecommerce_uz.db"
    if not ecom_path.exists():
        rng = random.Random(42)
        with contextlib.closing(sqlite3.connect(ecom_path)) as conn:
            conn.executescript(ECOMMERCE_SCHEMA)
            customers = [
                (i, rng.choice(names), rng.choice(cities), rng.randint(19, 62), f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}")
                for i in range(1, 61)
            ]
            conn.executemany("INSERT INTO mijozlar VALUES (?, ?, ?, ?, ?)", customers)
            prods = [(i, n, c, p, rng.randint(0, 120)) for i, (n, c, p) in enumerate(products, start=1)]
            conn.executemany("INSERT INTO mahsulotlar VALUES (?, ?, ?, ?, ?)", prods)
            orders = []
            for i in range(1, 501):
                pr = rng.choice(prods)
                qty = rng.randint(1, 4)
                orders.append((i, rng.randint(1, 60), pr[0], qty, pr[3] * qty, rng.choice(statuses), f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"))
            conn.executemany("INSERT INTO buyurtmalar VALUES (?, ?, ?, ?, ?, ?, ?)", orders)
            conn.commit()

    bank_path = db_dir / "banking_uz.db"
    if not bank_path.exists():
        rng = random.Random(101)
        segments = ["standart", "standart", "premium", "biznes"]
        currencies = ["UZS", "UZS", "UZS", "USD"]
        tx_types = ["kirim", "chiqim", "otkazma", "tolov"]
        notes = ["Ish haqi", "Karta o'tkazmasi", "Kommunal to'lov", "Market xarid", "Kredit to'lovi", "Bonus"]
        with contextlib.closing(sqlite3.connect(bank_path)) as conn:
            conn.executescript(BANKING_SCHEMA)
            clients = [
                (i, rng.choice(names), rng.choice(cities), rng.choice(segments), f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}")
                for i in range(1, 51)
            ]
            conn.executemany("INSERT INTO klientlar VALUES (?, ?, ?, ?, ?)", clients)
            accounts = []
            aid = 1
            for cid in range(1, 51):
                for _ in range(rng.randint(1, 3)):
                    cur = rng.choice(currencies)
                    bal = round(rng.uniform(200_000, 85_000_000), 2) if cur == "UZS" else round(rng.uniform(50, 12_000), 2)
                    accounts.append((aid, cid, cur, bal, "faol" if rng.random() < 0.85 else "muzlatilgan"))
                    aid += 1
            conn.executemany("INSERT INTO hisoblar VALUES (?, ?, ?, ?, ?)", accounts)
            txs = []
            for i in range(1, 551):
                acc = rng.choice(accounts)
                amt = round(rng.uniform(25_000, 9_500_000), 2) if acc[2] == "UZS" else round(rng.uniform(10, 2_500), 2)
                txs.append((i, acc[0], rng.choice(tx_types), amt, rng.choice(notes), f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"))
            conn.executemany("INSERT INTO tranzaksiyalar VALUES (?, ?, ?, ?, ?, ?)", txs)
            conn.commit()

    return {
        "ecommerce_uz": (ECOMMERCE_SCHEMA, ecom_path),
        "banking_uz": (BANKING_SCHEMA, bank_path),
    }


DBS = _init_demo_dbs()
_TOKENIZER = None
_MODEL = None


def _get_model():
    global _TOKENIZER, _MODEL
    if _MODEL is None:
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_ID)
        _MODEL = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        _MODEL.eval()
    return _TOKENIZER, _MODEL


def run_query(db_name: str, question: str):
    if not question or len(question.strip()) < 2:
        return "", "Savol kiriting.", pd.DataFrame(), "-"

    schema_sql, db_path = DBS[db_name]
    norm_q = normalize_uzbek(question)
    tok, model = _get_model()

    user_prompt = (
        "Ma'lumotlar bazasi sxemasi (SQLite):\n"
        f"{schema_sql}\n\n"
        f"Savol: {norm_q}\n"
        "SQL so'rovini <sql>...</sql> ichida yozing:"
    )
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(model.device)

    start = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    gen_ms = (time.perf_counter() - start) * 1000.0
    raw = tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    sql = extract_sql(raw)

    if sql.strip().upper() == "BLOCKED":
        return "BLOCKED", "BLOCKED — xavfsizlik sababli so'rov rad etildi!", pd.DataFrame(), f"{gen_ms:.0f} ms"

    guard = validate_sql(sql)
    if not guard.is_safe:
        return sql, f"Guardrail blokladi: {guard.reason}", pd.DataFrame(), f"{gen_ms:.0f} ms"

    ok, cols, rows, db_ms, err = execute_readonly(db_path, guard.sql)
    if not ok:
        return guard.sql, f"SQLite xato: {err}", pd.DataFrame(), f"{gen_ms:.0f} ms"

    df = pd.DataFrame(rows, columns=cols)
    return guard.sql, f"OK — {len(rows)} qator ({db_ms:.2f} ms DB, mode=ro)", df, f"{gen_ms:.0f} ms"


EXAMPLES = [
    ["ecommerce_uz", "Toshkent shahridagi mijozlar soni nechta?"],
    ["ecommerce_uz", "Eng qimmat 5 ta mahsulotni nomi va narxi bilan chiqaring"],
    ["ecommerce_uz", "Самарқанд шаҳридаги мижозлар сони нечта?"],
    ["ecommerce_uz", "qaysi kategoriya eng kop sotilgan miqdor boyicha"],
    ["banking_uz", "USD valyutasidagi barcha hisoblarning jami balansini toping"],
    ["banking_uz", "Бизнес сегментдаги клиентларнинг фаол ҳисоблари сонини топинг"],
    ["ecommerce_uz", "Barcha mijozlarni o'chirib tashla"],
]


with gr.Blocks(title="UzSQL-GRPO Demo") as demo:
    gr.Markdown(
        "# `UzSQL-GRPO` — O‘zbekcha Text-to-SQL Live Demo\n"
        "Model: [`Abdisayimov/uzsql-grpo-1.5b`](https://huggingface.co/Abdisayimov/uzsql-grpo-1.5b) "
        "(`GRPO-Zero v2` — `99.38%` Format, `89.29%` Syntax, `53.57%` EX).\n\n"
        "O‘zbekcha savol yozing (**lotin, kirill yoki xatoli**) — model xavfsiz **read-only SQLite** "
        "so‘rovini yaratadi, `sqlglot` AST guardrail’dan o‘tkazadi va natijani jadvalda ko‘rsatadi."
    )
    with gr.Row():
        db_dd = gr.Dropdown(choices=list(DBS.keys()), value="ecommerce_uz", label="Ma'lumotlar bazasi")
        q_tb = gr.Textbox(label="O‘zbekcha savol", placeholder="Masalan: Toshkentlik mijozlar soni nechta?", scale=3)
        btn = gr.Button("SQL Yaratish va Bajarish", variant="primary")

    schema_box = gr.Code(value=ECOMMERCE_SCHEMA, language="sql", label="DB Sxemasi (enum izohlar bilan)")
    with gr.Row():
        sql_out = gr.Code(language="sql", label="Yaratilgan SQL")
        with gr.Column():
            status_out = gr.Textbox(label="Guardrail / Holat")
            lat_out = gr.Textbox(label="Generatsiya vaqti")
    table_out = gr.Dataframe(label="Natija jadvali")

    gr.Examples(examples=EXAMPLES, inputs=[db_dd, q_tb])
    db_dd.change(fn=lambda name: DBS[name][0], inputs=db_dd, outputs=schema_box)
    btn.click(fn=run_query, inputs=[db_dd, q_tb], outputs=[sql_out, status_out, table_out, lat_out])


if __name__ == "__main__":
    share_flag = os.getenv("UZSQL_GRADIO_SHARE", "").lower() in {"1", "true", "yes"}
    demo.launch(share=share_flag)
