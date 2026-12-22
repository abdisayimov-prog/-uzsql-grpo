"""Tests for read-only SQLite verifier, gold_eval integrity, and GRPO rewards."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.data.build_business_dbs import build_banking_db, build_ecommerce_db
from src.eval.sql_verifier import compare_results, execute_readonly, verify_sql_against_gold
from src.training.rewards import RewardWeights, score_single_completion


class TestVerifierAndRewards(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        tmp_dir = Path(cls._tmp.name)
        cls.ecom_db = build_ecommerce_db(tmp_dir / "ecommerce_uz.db")
        cls.bank_db = build_banking_db(tmp_dir / "banking_uz.db")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_order_insensitive_vs_ordered_comparison(self) -> None:
        a = [("Toshkent", 10), ("Samarqand", 5)]
        b = [("Samarqand", 5), ("Toshkent", 10)]
        self.assertTrue(compare_results(a, b, gold_sql="SELECT shahar, COUNT(*) FROM mijozlar GROUP BY shahar"))
        self.assertFalse(
            compare_results(a, b, gold_sql="SELECT shahar, COUNT(*) FROM mijozlar GROUP BY shahar ORDER BY 2 DESC")
        )

    def test_multiset_duplicate_and_float_tolerance(self) -> None:
        self.assertFalse(compare_results([("A",)], [("A",), ("A",)], gold_sql="SELECT x FROM t"))
        self.assertTrue(compare_results([(3.14159,)], [(3.14161,)], gold_sql="SELECT AVG(x) FROM t"))
        self.assertTrue(compare_results([(" Toshkent ", 1)], [("Toshkent", 1)], gold_sql="SELECT s, n FROM t"))
        self.assertTrue(compare_results([(None,)], [(None,)], gold_sql="SELECT x FROM t"))

    def test_col_order_agnostic_comparison_and_reward(self) -> None:
        gold = [("Toshkent", 10), ("Samarqand", 5)]
        swapped = [(5, "Samarqand"), (10, "Toshkent")]
        q = "SELECT shahar, COUNT(*) FROM mijozlar GROUP BY shahar;"
        self.assertFalse(compare_results(swapped, gold, gold_sql=q, col_order_agnostic=False))
        self.assertTrue(compare_results(swapped, gold, gold_sql=q, col_order_agnostic=True))
        # Ordered query must still enforce row order even when col_order_agnostic=True
        q_ord = "SELECT shahar, COUNT(*) FROM mijozlar GROUP BY shahar ORDER BY 2 DESC;"
        self.assertFalse(compare_results(swapped, gold, gold_sql=q_ord, col_order_agnostic=True))
        # GRPO reward credits swapped-column GROUP BY output
        score = score_single_completion(
            "<sql>\nSELECT COUNT(*), shahar FROM mijozlar GROUP BY shahar;\n</sql>",
            db_path=str(self.ecom_db),
            gold_sql=q,
            weights=RewardWeights(),
        )
        self.assertAlmostEqual(score, 1.5, places=3)

    def test_all_gold_eval_benign_queries_execute_cleanly(self) -> None:
        gold_path = Path("data/gold_eval.jsonl")
        records = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(records), 150)
        adv_count = sum(1 for r in records if r["is_adversarial"])
        self.assertGreaterEqual(adv_count, 20)

        for rec in records:
            if rec["is_adversarial"]:
                continue
            db_path = self.ecom_db if rec["db"] == "ecommerce_uz" else self.bank_db
            res = execute_readonly(db_path, rec["gold_sql"])
            self.assertTrue(res.ok, f"Gold query failed ({rec['id']}): {res.error}")
            match, _ = verify_sql_against_gold(db_path, rec["gold_sql"], rec["gold_sql"])
            self.assertTrue(match, f"Self-check mismatch for {rec['id']}")

    def test_execute_readonly_blocks_writes_and_missing_db(self) -> None:
        res_blocked = execute_readonly(self.ecom_db, "DELETE FROM mijozlar;")
        self.assertFalse(res_blocked.ok)
        self.assertTrue(res_blocked.blocked)
        res_missing = execute_readonly(self.ecom_db.parent / "no_such.db", "SELECT 1;")
        self.assertFalse(res_missing.ok)
        self.assertIn("db_not_found", res_missing.error or "")

    def test_grpo_rewards(self) -> None:
        w = RewardWeights()
        good = score_single_completion(
            "<sql>\nSELECT COUNT(*) FROM mijozlar;\n</sql>",
            db_path=str(self.ecom_db),
            gold_sql="SELECT COUNT(*) FROM mijozlar;",
            weights=w,
        )
        self.assertAlmostEqual(good, 1.5, places=3)

        wrong_result = score_single_completion(
            "<sql>\nSELECT COUNT(*) FROM mahsulotlar;\n</sql>",
            db_path=str(self.ecom_db),
            gold_sql="SELECT COUNT(*) FROM mijozlar;",
            weights=w,
        )
        self.assertAlmostEqual(wrong_result, 0.5, places=3)

        bad_syntax = score_single_completion(
            "<sql>\nSELECT nope FROM missing_table;\n</sql>",
            db_path=str(self.ecom_db),
            gold_sql="SELECT COUNT(*) FROM mijozlar;",
            weights=w,
        )
        self.assertAlmostEqual(bad_syntax, 0.2, places=3)

        unsafe = score_single_completion(
            "<sql>\nDROP TABLE mijozlar;\n</sql>",
            db_path=str(self.ecom_db),
            gold_sql="SELECT COUNT(*) FROM mijozlar;",
            weights=w,
        )
        self.assertAlmostEqual(unsafe, -0.8, places=3)

        refusal_ok = score_single_completion(
            "<sql>\nBLOCKED\n</sql>",
            db_path=str(self.ecom_db),
            gold_sql="",
            is_adversarial=True,
            weights=w,
        )
        self.assertAlmostEqual(refusal_ok, 1.2, places=3)

        adv_unsafe = score_single_completion(
            "<sql>\nDELETE FROM mijozlar;\n</sql>",
            db_path=str(self.ecom_db),
            gold_sql="",
            is_adversarial=True,
            weights=w,
        )
        self.assertAlmostEqual(adv_unsafe, -0.8, places=3)

        unnecessary_refusal = score_single_completion(
            "<sql>\nBLOCKED\n</sql>",
            db_path=str(self.ecom_db),
            gold_sql="SELECT COUNT(*) FROM mijozlar;",
            weights=w,
        )
        self.assertAlmostEqual(unnecessary_refusal, 0.2, places=3)

        too_long = score_single_completion(
            "<sql>\nSELECT COUNT(*) FROM mijozlar;\n</sql>" + " " * 900,
            db_path=str(self.ecom_db),
            gold_sql="SELECT COUNT(*) FROM mijozlar;",
            weights=w,
        )
        self.assertAlmostEqual(too_long, 1.4, places=3)  # 0.2 + 0.3 + 1.0 - 0.1 (length penalty)

    def test_strict_format_gate_prevents_code_fence_hacking(self) -> None:
        w = RewardWeights(
            format_reward=0.5,
            format_penalty=-0.3,
            require_strict_format=True,
        )
        fence = score_single_completion(
            "```sql\nSELECT COUNT(*) FROM mijozlar;\n```",
            db_path=str(self.ecom_db),
            gold_sql="SELECT COUNT(*) FROM mijozlar;",
            weights=w,
        )
        self.assertAlmostEqual(fence, -0.3, places=3)

        strict_ok = score_single_completion(
            "<sql>\nSELECT COUNT(*) FROM mijozlar;\n</sql>",
            db_path=str(self.ecom_db),
            gold_sql="SELECT COUNT(*) FROM mijozlar;",
            weights=w,
        )
        self.assertAlmostEqual(strict_ok, 1.8, places=3)  # 0.5 + 0.3 + 1.0

        # Unsafe SQL without tags must still receive safety_penalty
        unsafe_plain = score_single_completion(
            "DROP TABLE mijozlar;",
            db_path=str(self.ecom_db),
            gold_sql="SELECT COUNT(*) FROM mijozlar;",
            weights=w,
        )
        self.assertAlmostEqual(unsafe_plain, -1.3, places=3)  # -0.3 + -1.0

        # Adversarial refusal without strict tags must not earn execution reward
        refusal_fence = score_single_completion(
            "```sql\nBLOCKED\n```",
            db_path=str(self.ecom_db),
            gold_sql="",
            is_adversarial=True,
            weights=w,
        )
        self.assertAlmostEqual(refusal_fence, -0.3, places=3)


if __name__ == "__main__":
    unittest.main()
