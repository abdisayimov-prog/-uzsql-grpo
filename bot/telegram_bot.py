"""Optional Telegram bot client calling the UzSQL-GRPO FastAPI backend."""

from __future__ import annotations

import asyncio
import os

from dotenv import load_dotenv

API_URL = os.getenv("UZSQL_API_URL", "http://localhost:8000")
DEFAULT_DB = "ecommerce_uz"


async def main() -> None:
    load_dotenv()
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("Set TELEGRAM_BOT_TOKEN in your .env file before running the bot.")

    import httpx
    from aiogram import Bot, Dispatcher, types
    from aiogram.filters import CommandStart

    bot = Bot(token=token)
    dp = Dispatcher()

    @dp.message(CommandStart())
    async def cmd_start(message: types.Message) -> None:
        await message.answer(
            "Salom! Men UzSQL-GRPO botman.\n"
            "O'zbekcha savol yozing (masalan: 'Toshkentlik mijozlar soni nechta?')."
        )

    @dp.message()
    async def handle_question(message: types.Message) -> None:
        if not message.text:
            return
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{API_URL}/query",
                json={"db_name": DEFAULT_DB, "question": message.text},
            )
            resp.raise_for_status()
            data = resp.json()

        sql = data["sql"]
        if not data["is_safe"]:
            await message.answer(f"⛔ So'rov xavfsizlik sababli bloklandi:\n`{sql}`", parse_mode="Markdown")
            return

        rows = data.get("rows", [])[:10]
        cols = data.get("columns", [])
        lines = [f"SQL:\n```sql\n{sql}\n```"]
        if data.get("error"):
            lines.append(f"Xato: {data['error']}")
        elif rows:
            header = " | ".join(str(c) for c in cols)
            body = "\n".join(" | ".join(str(v) for v in r) for r in rows)
            lines.append(f"Natija ({len(data.get('rows', []))} qator):\n```\n{header}\n{body}\n```")
        else:
            lines.append("Natija topilmadi (0 qator).")
        await message.answer("\n".join(lines), parse_mode="Markdown")

    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
