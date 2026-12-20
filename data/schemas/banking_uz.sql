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
