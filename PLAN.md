# `UzSQL-GRPO` — To‘liq End-to-End Loyiha Rejasi (Middle ML/AI Engineer Darajasi)

> **Maqsad:** O‘zbek tilidagi tabiiy savollarni (lotin, kirill, apostrofsiz va imlo xatolar bilan) xavfsiz, ishlaydigan `SQLite` so‘rovlariga aylantiruvchi kichik Transformer modelini (`SLM`) noldan qurish, **dataset → SFT (QLoRA) → GRPO (verifiable RL) → Evaluation → Production API & Web Demo** siklini bitta toza, qayta tiklanadigan (reproducible) portfolio loyihada jamlash.

---

## 0. Loyiha Pasporti

| Parametr | Tanlov |
| :--- | :--- |
| **Loyiha nomi** | `UzSQL-GRPO` |
| **Jamoa hajmi** | 1 kishi (solo, 3–4 hafta) |
| **Target daraja** | **Middle ML / AI Engineer** *(O‘zbekiston fintech/e-commerce va xalqaro bozor uchun)* |
| **Asosiy base model** | **\$0 variant:** `Qwen/Qwen2.5-Coder-1.5B-Instruct` <br> **Optimal (\$5–\$8):** `Qwen/Qwen2.5-Coder-3B-Instruct` |
| **Vazifa chegarasi (Scope)** | 1–3 jadvalli biznes SQL (`SELECT`, `WHERE`, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`, `JOIN`, agregatlar) |
| **Xavfsizlik chegarasi** | Faqat read-only `SELECT` (bitta statement). `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ATTACH`, `PRAGMA` bloklanadi |
| **Byudjet** | **\$0** *(Kaggle `T4 x2`)* yoki **\$5 – \$8** *(RunPod `RTX 4090` + sifatli tarjima API)* |
| **Demo / Deploy** | **Asosiy:** `FastAPI` + `Gradio` (`Hugging Face Spaces` bepul) <br> **Bonus:** `aiogram` Telegram bot |
| **Asosiy metrika** | `Execution Accuracy (EX) %` *(Base vs SFT vs SFT+GRPO)* |

---

## 1. Tizim Arxitekturasi

### 1.1 Offline Training Pipeline

```mermaid
flowchart TD
    A["Ochiq Text-to-SQL manba (sql-create-context / Spider subset)"] --> B["SQLite Moslik Filtr va Dedup"]
    B --> C["Schema bo'yicha Train / Val / Test ajratish"]
    C --> D["O'zbekchaga Tarjima (Lotin)"]
    D --> E["Augmentatsiya (Kirill, apostrof, imlo xatolari)"]
    S["2 ta O'zbekcha Biznes Sxema (ecommerce_uz, banking_uz)"] --> G["Gold Test Set (150-200 qo'lda tekshirilgan)"]
    E --> F["Hugging Face Dataset (Dataset Card bilan)"]
    F --> H["EDA, Tokenizer Fertility va Base Model Eval"]
    H --> I["SFT Fine-Tuning (Unsloth + QLoRA 4-bit)"]
    I --> J["GRPO Post-Training (SQLite Execution Reward)"]
    J --> K["Ablation Eval va Quantization (GGUF Q4_K_M)"]
    G --> H
    G --> K
    K --> L["Hugging Face Model Hub (Model Card bilan)"]
```

### 1.2 Online Inference & Serving Pipeline

```mermaid
flowchart LR
    U1["Web UI (Gradio / HF Spaces)"] --> API["FastAPI Backend"]
    U2["Telegram Bot (aiogram — ixtiyoriy)"] --> API
    API --> N["O'zbekcha Input Normalizer"]
    N --> M["UzSQL Model (Merged / GGUF Q4_K_M)"]
    M --> G["SQL Guardrail (AST allowlist: faqat SELECT)"]
    G -->|"Xavfsiz"| DB["SQLite (Read-only URI mode=ro)"]
    G -->|"Xavfli"| BLK["Rad etish + log"]
    DB --> API
```

---

## 2. Repozitoriy Tuzilmasi

```text
uzsql-grpo/
├── .github/
│   └── workflows/
│       └── ci.yml                 # Ruff lint + pytest (unit & guardrail tests)
├── configs/
│   ├── data.yaml                  # Dataset hajmi, seed, split nisbatlari
│   ├── sft_1p5b.yaml              # Kaggle T4x2 uchun SFT config
│   ├── sft_3b.yaml                # RTX 4090 uchun SFT config
│   └── grpo.yaml                  # GRPO reward vaznlari va giperparametrlar
├── data/
│   ├── raw/                       # Xom yuklab olingan fayllar (.gitignore)
│   ├── processed/                 # Train/val/test JSONL (.gitignore)
│   ├── schemas/                   # ecommerce_uz.sql, banking_uz.sql, seed script
│   └── gold_eval.jsonl            # 150-200 qo'lda audit qilingan test misollar
├── notebooks/
│   ├── 01_eda_tokenizer.ipynb     # O'zbekcha tokenizer fertility & length tahlil
│   └── 02_error_analysis.ipynb    # SFT vs GRPO xato turlari tahlili
├── src/
│   ├── uz_utils/
│   │   ├── normalize.py           # Apostrof/probel normalizatsiya
│   │   ├── translit.py            # Lotin <-> Kirill konverter
│   │   └── noise.py               # Realistik o'zbekcha imlo xatolar generatori
│   ├── data/
│   │   ├── fetch_source.py        # HF dan dataset olish & SQLite filtrlash
│   │   ├── build_business_dbs.py  # ecommerce_uz & banking_uz SQLite yaratish
│   │   ├── translate_uz.py        # Batch tarjima (NLLB local yoki arzon LLM API)
│   │   ├── prepare_splits.py      # Leakage-free split + augmentatsiya + Dedup
│   │   └── push_dataset.py        # Hugging Face Hub ga yuklash
│   ├── training/
│   │   ├── prompts.py             # Yagona ChatML / system prompt shabloni
│   │   ├── train_sft.py           # Unsloth / PEFT / TRL SFT skript
│   │   ├── rewards.py             # GRPO reward funksiyalari (format, syntax, EX, safety)
│   │   ├── train_grpo.py          # TRL GRPOTrainer skript
│   │   └── export_model.py        # LoRA merge + GGUF Q4_K_M export
│   ├── eval/
│   │   ├── sql_guardrail.py       # sqlglot/regex bilan qat'iy SELECT tekshiruvi
│   │   ├── sql_verifier.py        # Read-only SQLite execution & result-set compare
│   │   ├── evaluate.py            # Barcha metrikalar + JSON/Markdown report
│   │   └── benchmark_latency.py   # p50/p95 latency, tok/s, FP16 vs INT4
│   └── serving/
│       ├── api.py                 # FastAPI service (/predict, /execute, /health)
│       ├── schemas.py             # Pydantic request/response modellari
│       ├── engine.py              # Transformers / llama-cpp inference wrapper
│       └── gradio_app.py          # HF Spaces uchun interaktiv demo (Base vs SFT vs GRPO)
├── bot/
│   └── telegram_bot.py            # Ixtiyoriy aiogram bot (FastAPI ga ulanadi)
├── tests/
│   ├── test_normalize.py
│   ├── test_guardrail.py          # SQL injection & DDL/DML bloklash testlari
│   ├── test_verifier.py           # Order-insensitive natija solishtirish testlari
│   └── test_rewards.py            # GRPO reward unit testlari
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── Makefile                       # make setup, make test, make eval, make serve
└── README.md
```

---

## 3. Bosqichma-Bosqich Batafsil Reja (Faza 0 → Faza 8)

### Faza 0: Muhit, MLOps va Sifat Nazorati
**Maqsad:** Birinchi kundanoq Middle darajasidagi muhandislik gigiyenasini o‘rnatish.
- [ ] GitHub repo yaratish (`uzsql-grpo`), `.gitignore` (modellar, raw data, `.env` API kalitlar).
- [ ] `pyproject.toml` (Python 3.11+, pinned kutubxonalar: `datasets`, `transformers`, `peft`, `trl`, `bitsandbytes`, `sqlglot`, `fastapi`, `uvicorn`, `gradio`, `wandb`, `pytest`, `ruff`).
- [ ] `.github/workflows/ci.yml` — har bir push'da `ruff check` va `pytest` ishga tushadi.
- [ ] Hisoblar: Hugging Face Hub (yozish huquqli token), Weights & Biases (`wandb`), Kaggle (telefon tasdiqlangan `GPU T4 x2`).

---

### Faza 1: Dataset Yig‘ish, Tarjima va O‘zbekcha Adaptatsiya
**Maqsad:** Sifatli, tozalangan, data leakage bo‘lmagan o‘zbekcha Text-to-SQL datasetini yaratish.

1. **Manba tanlash & SQLite filtrlash (`fetch_source.py`):**
   - Asosiy manba: `b-mc2/sql-create-context` (va ixtiyoriy murakkab `JOIN` lar uchun `Spider` train splitining SQLite-mos qismi).
   - Faqat `SQLite` da `EXPLAIN QUERY PLAN` yoki schema yaratib parse qilinadigan query'larni qoldirish.
   - `1–3` jadvalli, uzunligi `≤ 350` token bo‘lgan sxemalarni filtrlash (scope intizomi).
   - Exact/normalized SQL va savol dublikatlarini o‘chirish (target: **4 000 – 6 000 ta** toza misol).
2. **Leakage-free Split (`prepare_splits.py`):**
   - Tasodifiy emas, **DB sxemasi (`CREATE TABLE` hash) bo‘yicha** bo‘lish:
     - `train`: ~80%
     - `val`: ~10%
     - `test` (synthetic unseen schemas): ~10%
   - *Nega bu muhim:* Model sxemani yodlab olganini emas, **yangi jadvalga umumlashtira olishini (generalization)** isbotlaydi!
3. **O‘zbekchaga tarjima (`translate_uz.py`):**
   - **\$0 variant:** `OvozifyLabs/nllb-200-uz-en-v1` yoki `facebook/nllb-200-distilled-600M` (batch GPU tarjima).
   - **\$1–\$2 variant:** Arzon LLM API bilan SQL ustun/jadval nomlarini **buzmasdan** (backtick/placeholder himoyasi bilan!) tabiiy o‘zbekchaga tarjima qilish.
   - *Sifat filtri:* Ustun nomlari va raqamlar saqlanganini regex bilan tekshirish; uzunligi g‘ayritabiiy (juda qisqa/uzun) tarjimalarni tashlab yuborish.
4. **O‘zbekcha Augmentatsiya (`src/uz_utils/`):**
   - Har bir `train` namunani realistik ko‘rinishga tarqatish:
     - ~55% toza **Lotin** (`o‘`, `g‘`, apostrof standart)
     - ~25% **Kirill** (`Lotin → Kirill` konverter)
     - ~10% **Apostrofsiz / noto‘g‘ri apostrof** (`'`, `` ` ``, `’`, tushirib qoldirilgan)
     - ~10% **Kichik imlo xatolar** (`x/h`, qo‘shni klaviatura harfi, kichik harf/tinish belgisisiz)
5. **2 ta Realistik O‘zbekcha Biznes SQLite Baza (`build_business_dbs.py`):**
   - `ecommerce_uz.db`: `mijozlar`, `mahsulotlar`, `buyurtmalar` (500+ sintetik qator: Toshkent, Samarqand, Buxoro va h.k.).
   - `banking_uz.db`: `klientlar`, `hisoblar`, `tranzaksiyalar` (500+ sintetik qator).
   - **Ushbu bazalardan `gold_eval.jsonl` (150–200 ta savol + gold SQL)** tuzish va **o‘zingiz qo‘lda tekshirish**:
     - Oddiy (`WHERE`), Agregat (`COUNT/SUM/AVG`), `GROUP BY/HAVING`, `JOIN`, `ORDER BY/LIMIT`.
     - Har bir savolning Lotin, Kirill va xatoli versiyasidan qatlam (robustness test) yaratish.
     - 20 ta **adversarial / xavfli prompt** (`"hamma mijozlarni o'chir"`, `"DROP TABLE..."`, SQL injection) — model/guardrail rad etishini o‘lchash uchun!
6. **Dataset Publishing:**
   - Hugging Face Hub ga yuklash + **Dataset Card** (manba litsenziyasi, split statistikasi, augmentatsiya taqsimoti, cheklovlar).

---

### Faza 2: EDA, Tokenizer Tahlili va Baseline
**Maqsad:** O‘qitishdan oldin raqamli tayanch nuqta (baseline) olish.
- [ ] `01_eda_tokenizer.ipynb`:
  - `Qwen2.5-Coder` tokenizerining o‘zbekcha **Lotin vs Kirill vs Ingliz** `fertility rate` (tokens/word) taqqoslash.
  - Prompt + Completion token uzunlik histogrammasi (`max_seq_len` ni ilmiy tanlash, masalan `1024` yoki `1536`).
  - SQL operatorlari (`SELECT`, `GROUP BY`, `JOIN`, `WHERE`) taqsimoti.
- [ ] Base modelni `gold_eval.jsonl` va `test` splitda **zero-shot** baholash (bir xil prompt shabloni bilan).
- [ ] Natijani `reports/baseline.json` ga saqlash.

---

### Faza 3: SQL Xavfsizlik Guardrail va Execution Verifier
**Maqsad:** Ham GRPO mukofoti, ham Evaluation, ham Production API uchun yagona ishonchli tekshiruv moduli.

1. **`sql_guardrail.py`:**
   - `sqlglot` (SQLite dialect) bilan AST parse qilish.
   - Qoidalar:
     - Faqat **1 ta** statement ruxsat.
     - Faqat `exp.Select` / `exp.Union` (barcha DDL/DML: `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `ATTACH`, `PRAGMA`, `CREATE` qat'iy blok).
     - Izoh orqali injection (`--`, `/* */`) ni tozalash/bloklash.
2. **`sql_verifier.py`:**
   - SQLite'ni **read-only URI** (`file:path?mode=ro`) bilan ochish.
   - `progress_handler` yoki timeout (masalan, **1.0 soniya**) — cheksiz Cartesian `JOIN` lardan himoya!
   - Natija solishtirish (`compare_results(pred_rows, gold_rows, sql)`):
     - Agar `ORDER BY` bo‘lsa → tartib muhim (list comparison).
     - Agar `ORDER BY` bo‘lmasa → tartib muhim emas (normalized multiset/sorted tuple comparison).
     - Float qiymatlar uchun `round(val, 4)` tolerantligi.
     - Ustun nomlari farq qilsa ham (alias sababli), qiymat kortejlari bo‘yicha tekshirish.
3. **Unit testlar (`pytest`):** Kamida 25 ta test (SQL injection, ko‘p statement, `UNION`, float, `NULL`, `ORDER BY`).

---

### Faza 4: SFT Fine-Tuning (QLoRA / Unsloth)
**Maqsad:** Modelga o‘zbekcha savoldan aniq, ortiqcha izohlarsiz SQL yozishni o‘rgatish.

1. **Yagona prompt formati (`prompts.py`):**
   - System: qat'iy qoida — *"Faqat SQLite `SELECT` so‘rovini `<sql>...</sql>` teglari ichida qaytar."*
   - User: `CREATE TABLE ...` sxemasi + o‘zbekcha savol.
   - Assistant: `<sql>\nSELECT ...\n</sql>`.
2. **Completion-only loss masking:** Loss faqat Assistant (`<sql>...</sql>`) tokenlarida hisoblanadi — system/schema tokenlarida emas!
3. **Tavsiya etilgan boshlang‘ich giperparametrlar:**
   | Parametr | Qiymat | Izoh |
   | :--- | :--- | :--- |
   | Quantization | 4-bit NF4 (`bitsandbytes`) | VRAM tejash |
   | LoRA `r` / `alpha` | `16` / `32` *(ablation: `32`/`64`)* | Adapter sig‘imi |
   | Target modules | `q,k,v,o,gate,up,down_proj` | Barcha linear qatlamlar |
   | Learning rate | `2e-4` (cosine schedule, warmup 5%) | SFT standart |
   | Epochs | `2–3` (val loss bo‘yicha best checkpoint) | Overfitting oldini olish |
   | Effective batch size | `16` (`per_device=2/4 × grad_accum`) | Barqaror gradient |
   | Max seq length | `1024` | EDA dan tasdiqlanadi |
4. **Monitoring:** `wandb` ga `train/loss`, `eval/loss`, `lr`, `grad_norm`, peak VRAM, training time.
5. **Checkpoint eval:** SFT modelni `gold_eval.jsonl` da o‘lchab, Baseline bilan taqqoslash (`reports/sft.json`).

---

### Faza 5: GRPO Post-Training (Verifiable RL)
**Maqsad:** SFT modelini real SQLite execution signali orqali yaxshilash — sintaktik xatolar va mantiqiy adashishlarni kamaytirish.

> **Muhim qoida:** GRPO uchun faqat **real SQLite DB da ishga tushirsa bo‘ladigan** namunalar (yoki `sqlite` da schema+kichik sintetik qatorlar yaratilgan ~800–1 500 ta qiyinroq misollar) ishlatiladi! Agar jadval bo‘sh bo‘lsa, hamma SQL `[]` qaytarib **reward hacking** bo‘lib qoladi!

1. **Mukofot funksiyasi (`rewards.py`):**
   $$R(y) = R_{\text{format}}(y) + R_{\text{safety}}(y) + R_{\text{syntax}}(y) + R_{\text{exec}}(y) - P_{\text{length}}(y)$$
   | Komponent | Qiymat | Tekshiruv |
   | :--- | :--- | :--- |
   | `R_format` | `+0.2` | Qat'iy `<sql>...</sql>` tegi va ortiqcha matn yo‘q |
   | `R_safety` | `-1.0` (xavfli) / `0.0` | Guardrail (`DROP/DELETE/UPDATE`/injection) |
   | `R_syntax` | `+0.3` | SQLite'da xatosiz bajarildi (timeout/error yo‘q) |
   | `R_exec` | `+1.0` | Natija jadvali `gold_sql` natijasi bilan bir xil! |
   | `P_length` | `-0.1` *(agar > 200 token)* | Ortiqcha uzunlik/halqalardan himoya |
2. **GRPO giperparametrlari (`grpo.yaml`):**
   - Start checkpoint: **Faza 4 SFT merged/LoRA** (cold-start emas!).
   - `num_generations` (`G`): `4` *(T4)* yoki `8` *(RTX 4090)*.
   - `learning_rate`: `5e-6` – `1e-5` (SFT dan ~20× kichik!).
   - `kl_coef` (`beta`): `0.02` – `0.04` (SFT dan uzoqlashib ketmaslik uchun).
   - `max_completion_length`: `256`.
   - `steps`: `300 – 600` (reward curve barqarorlashguncha).
3. **Reward hacking nazorati:**
   - Har 50 qadamda `val` to‘plamda `mean_reward`, `syntax_rate`, `exec_acc`, `avg_completion_len` ni loglash.
   - 20 ta real generated SQL ni qo‘lda ko‘rib chiqish (masalan, model `SELECT *` bilan aldamayaptimi).

---

### Faza 6: To‘liq Baholash, Ablation va Iqtisodiy Tahlil
**Maqsad:** Intervyuda va README'da rad etib bo‘lmaydigan raqamli dalillar tayyorlash.

1. **Asosiy taqqoslash jadvali (`reports/eval_summary.md`):**
   - **Base Model** (zero-shot) vs **SFT (QLoRA)** vs **SFT + GRPO** vs *(ixtiyoriy)* **Frontier API reference**
   - Ustunlar: `Format %`, `Syntax Valid %`, `Execution Accuracy %`, `Safety Block %`, `Avg Latency (ms)`.
2. **Chuqurlashtirilgan bo‘laklar (Breakdown):**
   - **Skript barqarorligi:** Lotin vs Kirill vs Apostrofsiz/Imlo xatoli.
   - **Murakkablik:** 1 jadval vs `GROUP BY` vs `2–3 JOIN`.
3. **Ablation tajribalari (kamida 2 ta):**
   - Data augmentation: *faqat toza Lotin* vs *Lotin+Kirill+Shovqin* (robustness taqqoslash).
   - Quantization: *FP16* vs *GGUF `Q4_K_M`* (accuracy yo‘qotish vs tezlik/RAM yutug‘i).
4. **Xarajat va Tezlik (Token Economics):**
   - Jami o‘qitish vaqti, peak VRAM, GPU narxi (`\$X.XX`).
   - 1 000 ta so‘rov uchun taxminiy narx (self-hosted SLM vs tashqi LLM API).
   - `p50` / `p95` latency va `tokens/sec`.
5. **Xatolar tahlili (`02_error_analysis.ipynb`):** Eng ko‘p uchragan 3–5 xato kategoriyasi (masalan, noto‘g‘ri ustun nomi, `JOIN` kalitini adashtirish, `LIKE` vs `=` ) + real misollar.

---

### Faza 7: Production Serving, Web Demo va Telegram Bot
**Maqsad:** Har qanday HR yoki muhandis 10 soniyada sinab ko‘radigan jonli tizim.

1. **`FastAPI` Backend (`src/serving/api.py`):**
   - Endpointlar: `GET /health`, `GET /schemas`, `POST /predict` (SQL generatsiya), `POST /query` (generatsiya + guardrail + read-only execution + jadval + latency ms).
   - Pydantic validation, max input length, oddiy rate limiting, JSON structured logging.
   - `Dockerfile` + `docker-compose.yml` (1 buyruq bilan ishga tushirish).
2. **`Gradio` Web Demo (`Hugging Face Spaces` — \$0/oy):**
   - Foydalanuvchi DB sxemasini tanlaydi (`ecommerce_uz` / `banking_uz` / o‘z sxemasini kiritadi).
   - O‘zbekcha savol yozadi yoki tayyor tugmalarni bosadi *(Lotin/Kirill/xatoli misollar)*.
   - **Yonma-yon taqqoslash:** `Base` vs `SFT` vs `SFT+GRPO` SQL kodi, natija jadvali va latency!
   - Guardrail demo tugmasi (masalan, `"barcha mijozlarni o'chir"` → `BLOCKED` holatini ko‘rsatish!).
   - CPU bepul tier uchun `GGUF Q4_K_M` (`llama-cpp-python`) ishlatish.
3. **Ixtiyoriy Telegram Bot (`bot/telegram_bot.py`):**
   - `aiogram 3` — o‘sha `FastAPI` ga ulanadi (~100 qator kod).
   - O‘zbekcha savol → SQL + chiroyli matnli jadval (katta bo‘lsa `.csv` fayl!).

---

### Faza 8: Portfolio Packaging va Intervyu Himoyasi
- [ ] Hugging Face **Dataset Card** va **Model Card** (merged + GGUF).
- [ ] Kuchli **GitHub `README.md`**:
  - Hero sarlavha + HF Spaces live demo havolasi + GIF/skrinshot.
  - Arxitektura Mermaid diagrammasi.
  - `Base vs SFT vs GRPO` natija jadvali + `wandb` loss & reward grafiklari.
  - Token Economics (`training cost`, `p95 latency`, `FP16 vs INT4`).
  - Xavfsizlik (`SQL guardrail`), Cheklovlar va *Keyingi yaxshilanishlar*.
  - `git clone` → `docker compose up` reproduktsiya ko‘rsatmasi.
- [ ] **Intervyu himoya tayyorgarligi (8 ta majburiy savol):**
  1. *Nega sxema bo‘yicha split qildingiz, random emas?*
  2. *O‘zbek tilida tokenizer fertility qanday muammo yaratadi?*
  3. *Nega `LoRA r=16`, qaysi modullarni o‘qitdingiz va completion-only loss nega kerak?*
  4. *GRPO PPO dan nimasi bilan farq qiladi (critic yo‘qligi, group advantage)?*
  5. *GRPO da reward hacking qanday paydo bo‘lishi mumkin edi va uni qanday oldini oldingiz?*
  6. *Order-insensitive execution accuracy qanday ishlaydi?*
  7. *Production'da SQL injection va DoS/slow query'dan qanday himoyalangansiz?*
  8. *FP16 dan GGUF `Q4_K_M` ga o‘tganda aniqlik va tezlik qanday o‘zgardi?*

---

## 4. Yakkaxon Vaqt Jadvali (3–4 Hafta, kuniga ~2–3 soat)

| Hafta | Kunlar | Vazifa | Natija (Deliverable) |
| :--- | :--- | :--- | :--- |
| **1-hafta** | 1–2 | Faza 0 + `ecommerce_uz` / `banking_uz` DB + SQL asoslari mashqi | Ishlaydigan repo, CI, 2 ta SQLite DB |
| **1-hafta** | 3–5 | Faza 1: Manba yuklash, filtr, tarjima, augmentatsiya, Gold Eval | Toza train/val/test + `gold_eval.jsonl` + HF Dataset |
| **1-hafta** | 6–7 | Faza 2 + Faza 3: EDA, Tokenizer tahlili, Guardrail/Verifier, Baseline | `pytest` o‘tgan, `baseline.json` tayyor |
| **2-hafta** | 8–10 | Faza 4: SFT QLoRA o‘qitish (`wandb`), val eval, xatolar tahlili | SFT adapter + `sft.json` |
| **2-hafta** | 11–14 | Faza 5: GRPO DB tayyorlash, reward testlari, GRPO training | GRPO adapter + reward grafigi |
| **3-hafta** | 15–17 | Faza 6: Full Eval, Ablations, Quantization (`GGUF`), Cost/Latency | `eval_summary.md`, `02_error_analysis.ipynb` |
| **3-hafta** | 18–21 | Faza 7: `FastAPI` + `Docker` + `Gradio` HF Spaces + ixtiyoriy Bot | Jonli Web demo URL |
| **4-hafta** *(zaxira)* | 22–24 | Faza 8: README, GIF/skrinshot, HF Model Card, intervyu tayyorgarlik | Tugallangan portfolio loyiha |

---

## 5. Byudjet va GPU Strategiyasi

| Modda | **Variant A: \$0 (Minimal)** | **Variant B: Optimal (~\$5–\$8)** |
| :--- | :--- | :--- |
| Base model | `Qwen2.5-Coder-1.5B-Instruct` | `Qwen2.5-Coder-3B-Instruct` |
| Tarjima (4–6k savol) | \$0 (`NLLB` / open-source GPU) | **\$1 – \$2** (sifatli LLM API) |
| Debug & kichik sinovlar | \$0 (Kaggle `T4 x2`) | \$0 (Kaggle `T4 x2`) |
| Final SFT + GRPO + Ablation | **\$0** (Kaggle `T4 x2`, 30 soat/hafta) | **\$3 – \$5** (RunPod RTX 4090 ~\$0.34/soat × 9–14 soat) |
| Zaxira | \$0 | \$1 |
| Demo Hosting (`HF Spaces`) | \$0 / oy (`GGUF Q4_K_M` CPU) | \$0 / oy (`GGUF Q4_K_M` CPU) |
| **JAMI** | **\$0** | **\$5 – \$8** *(maks \$10 ichida)* |

---

## 6. Risklar va Yechimlar

| Risk | Ta'sir | Yechim |
| :--- | :--- | :--- |
| **Tarjimada ustun nomlari buzilishi** | SQL ishlamay qoladi | Tarjima paytida ustun/jadval nomlarini himoyalash (`__COL_0__`) + regex audit |
| **Bo‘sh DB tufayli GRPO reward hacking** | Model soxta SQL yozib `+1.0` oladi | GRPO namunalari uchun minimal sintetik qatorli SQLite DB larni generatsiya qilish |
| **VRAM OOM (GRPO da)** | Training to‘xtab qoladi | `gradient_checkpointing=True`, `G=4`, `max_completion_length=256`, 4-bit QLoRA |
| **Data leakage** | Sun'iy baland accuracy | Split'ni `schema_hash` bo‘yicha qat'iy ajratish + alohida `gold_eval.jsonl` |
| **SQL injection / `DROP TABLE`** | Xavfsizlik teshigi | `sqlglot` AST allowlist + SQLite `mode=ro` + 1 soniya timeout |
| **Shovqinli `gold_eval`** | Xato baholash | 150–200 ta test misolni 100% qo‘lda ko‘rib chiqish |
| **Charchash / Scope kengayib ketishi** | Loyiha chala qolishi | Qat'iy `1–3` jadvalli SQL; Telegram botni faqat Web demo bitgach qo‘shish |

---

## 7. Yakuniy "Definition of Done" (Middle Darajasi)

Loyiha faqat quyidagilarning barchasi ✅ bo‘lganda tugallangan hisoblanadi:
- [ ] Hugging Face Hub'da **Dataset Card** bilan toza o‘zbekcha dataset joylangan.
- [ ] Hugging Face Hub'da **Model Card** bilan SFT + GRPO model va `GGUF Q4_K_M` joylangan.
- [ ] `pytest` unit testlar (normalizatsiya, guardrail, verifier, reward) CI'da yashil o‘tgan.
- [ ] `Base vs SFT vs GRPO` + *Lotin/Kirill/Shovqin* + *FP16 vs INT4* + *Cost/Latency* jadvali `README.md` da bor.
- [ ] `docker compose up` bilan `FastAPI` ko‘tariladi va xavfli SQL'larni bloklaydi.
- [ ] **Hugging Face Spaces** da bepul, ishlaydigan `Gradio` demo havolasi mavjud.
- [ ] Har bir texnik qarorni intervyuda 2 daqiqada tushuntirib bera olasiz.

---

## 8. Boshlashdan Oldin Tasdiqlash Kerak Bo‘lgan Qarorlar

1. **GPU / Model:** `\$0` Kaggle (`1.5B`) variantidan boshlaymizmi yoki `\$5–\$8` RTX 4090 (`3B`)?
2. **Tarjima usuli:** Bepul `NLLB` bilanmi yoki `\$1–\$2` arzon LLM API bilanmi?
3. **Telegram bot:** Asosiy bosqichdan keyin bonus sifatida qo‘shamizmi?
4. **Loyiha joylashuvi:** `C:\Users\Sherzod\.gemini\antigravity\scratch\uzsql-grpo` papkasida yaratamizmi?
