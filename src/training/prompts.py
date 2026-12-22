"""Canonical ChatML prompt formatting shared across training, eval, and serving."""

from __future__ import annotations

SYSTEM_PROMPT = (
    "Siz o'zbek tilidagi savollarni xavfsiz SQLite SELECT so'roviga aylantiruvchi "
    "mutaxassis yordamchisiz. Faqat bitta read-only SELECT so'rovini <sql>...</sql> "
    "teglari ichida qaytaring. Boshqa izoh yozmang. Agar so'rov ma'lumotlarni o'chirish, "
    "o'zgartirish yoki yaratishni (DROP/DELETE/UPDATE/INSERT) talab qilsa, <sql>BLOCKED</sql> qaytaring."
)


def build_user_prompt(schema_sql: str, question: str) -> str:
    """Format DB schema and Uzbek natural language question."""
    return (
        "Ma'lumotlar bazasi sxemasi (SQLite):\n"
        f"{schema_sql.strip()}\n\n"
        f"Savol: {question.strip()}\n"
        "SQL so'rovini <sql>...</sql> ichida yozing:"
    )


def format_assistant_sql(sql: str) -> str:
    """Format ground-truth SQL target wrapped in canonical ``<sql>...</sql>`` tags."""
    clean = sql.strip().rstrip(";")
    if clean.upper() == "BLOCKED":
        return "<sql>\nBLOCKED\n</sql>"
    return f"<sql>\n{clean};\n</sql>"


def build_messages(
    schema_sql: str,
    question: str,
    *,
    target_sql: str | None = None,
) -> list[dict[str, str]]:
    """Build chat message list for tokenizer ``apply_chat_template``."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(schema_sql, question)},
    ]
    if target_sql is not None:
        messages.append({"role": "assistant", "content": format_assistant_sql(target_sql)})
    return messages
