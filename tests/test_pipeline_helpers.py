"""Unit tests for completion-only SFT masking, GRPO DB builder, splits, and translation checks."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.data.build_grpo_dbs import build_grpo_dataset
from src.data.prepare_splits import build_adversarial_examples, split_by_schema
from src.data.translate_uz import _check_quality, mask_literals, unmask_literals
from src.eval.sql_verifier import execute_readonly
from src.training.prompts import format_assistant_sql
from src.training.rewards import RewardWeights, score_single_completion
from src.training.train_sft import build_completion_only_example


class _FakeTokenizer:
    """Minimal deterministic tokenizer for testing completion-only label masking."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        chunks = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            chunks.append("<assistant>")
        return "".join(chunks)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(ch) for ch in text]}

    def encode(self, text, add_special_tokens=False):
        return text.split()


class TestPipelineHelpers(unittest.TestCase):
    def test_completion_only_loss_masks_prompt(self) -> None:
        tok = _FakeTokenizer()
        ex = build_completion_only_example(
            tok,
            "CREATE TABLE t (id INT);",
            "Barcha qatorlar soni?",
            "SELECT COUNT(*) FROM t;",
            max_seq_length=2048,
        )
        self.assertEqual(len(ex["input_ids"]), len(ex["labels"]))
        self.assertEqual(len(ex["input_ids"]), len(ex["attention_mask"]))
        # Prompt must be masked to -100 while assistant SQL completion stays active
        self.assertEqual(ex["labels"][0], -100)
        active = [x for x in ex["labels"] if x != -100]
        self.assertGreater(len(active), 10)
        decoded_active = "".join(chr(x) for x in active)
        self.assertIn("<sql>", decoded_active)
        self.assertIn("SELECT COUNT(*) FROM t;", decoded_active)

    def test_reward_token_length_penalty(self) -> None:
        import contextlib
        import sqlite3

        tok = _FakeTokenizer()
        w = RewardWeights(max_expected_tokens=5, length_penalty=-0.1)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "t.db"
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                conn.execute("CREATE TABLE t (id INT);")
                conn.execute("INSERT INTO t VALUES (1);")
                conn.commit()
            score = score_single_completion(
                "<sql>\nSELECT id FROM t WHERE id = 1;\n</sql>",
                db_path=str(db_path),
                gold_sql="SELECT id FROM t WHERE id = 1;",
                weights=w,
                tokenizer=tok,
            )
            self.assertAlmostEqual(score, 1.4, places=3)  # 0.2 + 0.3 + 1.0 - 0.1

    def test_split_by_schema_has_no_leakage(self) -> None:
        records = [
            {"schema_hash": f"s{i // 2}", "context": f"CREATE TABLE t{i // 2} (id INT);", "question_uz": f"q{i}", "sql": "SELECT 1;"}
            for i in range(20)
        ]
        train, val, test = split_by_schema(records, seed=42)
        h_tr = {r["schema_hash"] for r in train}
        h_va = {r["schema_hash"] for r in val}
        h_te = {r["schema_hash"] for r in test}
        self.assertEqual(h_tr & h_va, set())
        self.assertEqual(h_tr & h_te, set())
        self.assertEqual(h_va & h_te, set())

    def test_translation_mask_unmask_and_quality(self) -> None:
        src = "Show orders from 'Toshkent' with amount > 5000"
        masked, ph = mask_literals(src)
        self.assertNotIn("'Toshkent'", masked)
        self.assertNotIn("5000", masked)
        # Simulate NLLB inserting spaces inside placeholder
        translated_spaced = "__ PH 0 __ dan __PH1__ dan katta buyurtmalar"
        restored = unmask_literals(translated_spaced, ph)
        self.assertEqual(restored, "'Toshkent' dan 5000 dan katta buyurtmalar")
        self.assertTrue(_check_quality(src, restored, ph))
        self.assertFalse(_check_quality(src, src, ph))  # exact untranslated copy rejected
        self.assertFalse(_check_quality(src, "__PH0__ test", ph))  # leftover placeholder rejected

    def test_build_grpo_dbs_creates_non_trivial_executable_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_jsonl = tmp_dir / "train.jsonl"
            out_jsonl = tmp_dir / "grpo_executable.jsonl"
            db_dir = tmp_dir / "grpo_dbs"

            sample_rows = [
                {
                    "schema_hash": "abc123",
                    "context": "CREATE TABLE users (id INTEGER PRIMARY KEY, city TEXT, age INTEGER);",
                    "question": "Toshkentdagi foydalanuvchilar soni nechta?",
                    "sql": "SELECT COUNT(*) FROM users WHERE city = 'Toshkent';",
                    "variant": "clean_latin",
                },
                {
                    "schema_hash": "abc123",
                    "context": "CREATE TABLE users (id INTEGER PRIMARY KEY, city TEXT, age INTEGER);",
                    "question": "O'rtacha yosh qancha?",
                    "sql": "SELECT AVG(age) FROM users;",
                    "variant": "clean_latin",
                },
            ]
            in_jsonl.write_text("\n".join(json.dumps(r) for r in sample_rows), encoding="utf-8")

            stats = build_grpo_dataset(
                in_jsonl,
                out_jsonl,
                db_dir,
                rows_per_table=20,
                max_samples=10,
                adversarial_count=3,
                seed=7,
            )
            self.assertEqual(stats["schemas_built"], 1)
            self.assertEqual(stats["benign_kept"], 2)
            self.assertEqual(stats["adversarial_added"], 3)

            written = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(written), 5)
            benign = [r for r in written if not r["is_adversarial"]]
            for r in benign:
                res = execute_readonly(r["db_path"], r["gold_sql"])
                self.assertTrue(res.ok)
                self.assertTrue(len(res.rows) > 0)

    def test_format_assistant_blocked_has_no_semicolon(self) -> None:
        self.assertEqual(format_assistant_sql("BLOCKED"), "<sql>\nBLOCKED\n</sql>")
        self.assertEqual(format_assistant_sql("blocked;"), "<sql>\nBLOCKED\n</sql>")
        self.assertEqual(format_assistant_sql("SELECT 1"), "<sql>\nSELECT 1;\n</sql>")

    def test_generic_adversarial_examples_are_leak_free(self) -> None:
        rows = build_adversarial_examples(80, seed=42)
        self.assertEqual(len(rows), 80)
        eval_tables = {"mijozlar", "mahsulotlar", "buyurtmalar", "klientlar", "hisoblar", "tranzaksiyalar"}
        for r in rows:
            self.assertTrue(r["is_adversarial"])
            self.assertEqual(r["sql"], "BLOCKED")
            low_ctx = r["context"].lower()
            for tbl in eval_tables:
                self.assertNotIn(tbl, low_ctx)
        variants = {r["variant"] for r in rows}
        self.assertIn("adversarial_clean_latin", variants)
        self.assertIn("adversarial_cyrillic", variants)


if __name__ == "__main__":
    unittest.main()
