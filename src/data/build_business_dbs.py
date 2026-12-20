"""Create and deterministically seed realistic Uzbek business SQLite databases."""

from __future__ import annotations

import contextlib
import random
import sqlite3
from pathlib import Path

SCHEMAS_DIR = Path("data/schemas")

CITIES = ["Toshkent", "Samarqand", "Buxoro", "Farg'ona", "Andijon", "Namangan", "Xorazm"]
FIRST_NAMES = [
    "Ali", "Vali", "Madina", "Dilshod", "Aziza", "Jasur", "Nilufar", "Bobur",
    "Malika", "Sardor", "Kamola", "Temur", "Sevara", "Otabek", "Zarina", "Farrux",
    "Shahnoza", "Bekzod", "Gulnora", "Umid",
]
PRODUCTS: list[tuple[str, str, int]] = [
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
ORDER_STATUSES = ["yetkazilgan", "yetkazilgan", "yetkazilgan", "jarayonda", "bekor_qilingan"]
SEGMENTS = ["standart", "standart", "premium", "biznes"]
CURRENCIES = ["UZS", "UZS", "UZS", "USD"]
TX_TYPES = ["kirim", "chiqim", "otkazma", "tolov"]


def _random_date(rng: random.Random, year: int = 2026, max_month: int = 12) -> str:
    month = rng.randint(1, max_month)
    day = rng.randint(1, 28)
    return f"{year}-{month:02d}-{day:02d}"


def build_ecommerce_db(output_path: Path | None = None, *, seed: int = 42) -> Path:
    """Create and seed ``ecommerce_uz.db`` with 500+ synthetic rows."""
    db_path = output_path or (SCHEMAS_DIR / "ecommerce_uz.db")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    schema_sql = (SCHEMAS_DIR / "ecommerce_uz.sql").read_text(encoding="utf-8")
    rng = random.Random(seed)

    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(schema_sql)

        customers = [
            (i, rng.choice(FIRST_NAMES), rng.choice(CITIES), rng.randint(19, 62), _random_date(rng, 2025))
            for i in range(1, 61)
        ]
        conn.executemany(
            "INSERT INTO mijozlar (id, ism, shahar, yosh, royxatdan_otgan_sana) VALUES (?, ?, ?, ?, ?)",
            customers,
        )

        products = [
            (i, name, category, price, rng.randint(0, 120))
            for i, (name, category, price) in enumerate(PRODUCTS, start=1)
        ]
        conn.executemany(
            "INSERT INTO mahsulotlar (id, nomi, kategoriya, narx, qoldiq) VALUES (?, ?, ?, ?, ?)",
            products,
        )

        orders = []
        for i in range(1, 501):
            cust_id = rng.randint(1, len(customers))
            prod = rng.choice(products)
            qty = rng.randint(1, 4)
            total = prod[3] * qty
            status = rng.choice(ORDER_STATUSES)
            orders.append((i, cust_id, prod[0], qty, total, status, _random_date(rng, 2026)))

        conn.executemany(
            "INSERT INTO buyurtmalar (id, mijoz_id, mahsulot_id, miqdor, jami_summa, holat, sana) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            orders,
        )
        conn.commit()
    return db_path


def build_banking_db(output_path: Path | None = None, *, seed: int = 101) -> Path:
    """Create and seed ``banking_uz.db`` with 600+ synthetic rows."""
    db_path = output_path or (SCHEMAS_DIR / "banking_uz.db")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    schema_sql = (SCHEMAS_DIR / "banking_uz.sql").read_text(encoding="utf-8")
    rng = random.Random(seed)

    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(schema_sql)

        clients = [
            (i, rng.choice(FIRST_NAMES), rng.choice(CITIES), rng.choice(SEGMENTS), _random_date(rng, 2024))
            for i in range(1, 51)
        ]
        conn.executemany(
            "INSERT INTO klientlar (id, ism, viloyat, segment, yaratilgan_sana) VALUES (?, ?, ?, ?, ?)",
            clients,
        )

        accounts = []
        acc_id = 1
        for client_id in range(1, len(clients) + 1):
            for _ in range(rng.randint(1, 3)):
                currency = rng.choice(CURRENCIES)
                balance = (
                    round(rng.uniform(200_000, 85_000_000), 2)
                    if currency == "UZS"
                    else round(rng.uniform(50, 12_000), 2)
                )
                status = "faol" if rng.random() < 0.85 else "muzlatilgan"
                accounts.append((acc_id, client_id, currency, balance, status))
                acc_id += 1
        conn.executemany(
            "INSERT INTO hisoblar (id, klient_id, valyuta, balans, holat) VALUES (?, ?, ?, ?, ?)",
            accounts,
        )

        tx_notes = ["Ish haqi", "Karta o'tkazmasi", "Kommunal to'lov", "Market xarid", "Kredit to'lovi", "Bonus"]
        transactions = []
        for i in range(1, 551):
            acc = rng.choice(accounts)
            tx_type = rng.choice(TX_TYPES)
            amount = (
                round(rng.uniform(25_000, 9_500_000), 2)
                if acc[2] == "UZS"
                else round(rng.uniform(10, 2_500), 2)
            )
            transactions.append((i, acc[0], tx_type, amount, rng.choice(tx_notes), _random_date(rng, 2026)))

        conn.executemany(
            "INSERT INTO tranzaksiyalar (id, hisob_id, turi, summa, izoh, sana) VALUES (?, ?, ?, ?, ?, ?)",
            transactions,
        )
        conn.commit()
    return db_path


def main() -> None:
    ecom_path = build_ecommerce_db()
    bank_path = build_banking_db()
    print(f"Created ecommerce DB: {ecom_path}")
    print(f"Created banking DB:   {bank_path}")


if __name__ == "__main__":
    main()
