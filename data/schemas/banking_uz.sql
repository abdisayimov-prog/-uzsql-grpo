CREATE TABLE IF NOT EXISTS klientlar (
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
-- tranzaksiyalar.izoh: 'Ish haqi', 'Karta o''tkazmasi', 'Kommunal to''lov', 'Market xarid', 'Kredit to''lovi', 'Bonus'
