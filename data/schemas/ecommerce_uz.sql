CREATE TABLE IF NOT EXISTS mijozlar (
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
-- buyurtmalar.holat: 'yetkazilgan', 'jarayonda', 'bekor_qilingan'
