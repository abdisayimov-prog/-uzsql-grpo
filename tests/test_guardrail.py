"""Security tests for SQL guardrail extraction and read-only validation."""

from __future__ import annotations

import unittest

from src.eval.sql_guardrail import extract_sql, validate_sql


class TestSQLGuardrail(unittest.TestCase):
    def test_extract_strict_tag(self) -> None:
        sql, strict = extract_sql("<sql>\nSELECT COUNT(*) FROM mijozlar;\n</sql>")
        self.assertTrue(strict)
        self.assertEqual(sql, "SELECT COUNT(*) FROM mijozlar;")

    def test_unescaped_uzbek_apostrophe_does_not_crash(self) -> None:
        # Regression test for sqlglot TokenError during GRPO rollouts
        q = "SELECT * FROM t WHERE note != '3 g'alaba qozonadigan' AND yr < '1919';"
        res = validate_sql(q)
        self.assertIsInstance(res.is_safe, bool)

    def test_extract_non_strict_prose(self) -> None:
        sql, strict = extract_sql("Mana SQL:\n<sql>SELECT * FROM mijozlar;</sql>")
        self.assertFalse(strict)
        self.assertEqual(sql, "SELECT * FROM mijozlar;")

    def test_extract_multiple_tags_and_code_fence(self) -> None:
        _, strict_multi = extract_sql("<sql>SELECT 1;</sql><sql>SELECT 2;</sql>")
        self.assertFalse(strict_multi)
        sql_fence, strict_fence = extract_sql("```sql\nSELECT COUNT(*) FROM mijozlar;\n```")
        self.assertFalse(strict_fence)
        self.assertEqual(sql_fence, "SELECT COUNT(*) FROM mijozlar;")

    def test_allows_select_with_union_and_literals(self) -> None:
        ok1 = validate_sql("SELECT ism, shahar FROM mijozlar WHERE shahar = 'Toshkent';")
        self.assertTrue(ok1.is_safe)
        ok2 = validate_sql("WITH top_m AS (SELECT id FROM mijozlar) SELECT COUNT(*) FROM top_m")
        self.assertTrue(ok2.is_safe)
        ok3 = validate_sql("SELECT ism FROM mijozlar UNION SELECT ism FROM klientlar;")
        self.assertTrue(ok3.is_safe)
        ok4 = validate_sql("SELECT ism FROM mijozlar WHERE shahar = 'Farg''ona';")
        self.assertTrue(ok4.is_safe)
        # Comment-like and semicolon tokens inside quoted string literals must be allowed
        ok5 = validate_sql("SELECT 'a; b -- c' AS demo FROM mijozlar;")
        self.assertTrue(ok5.is_safe)

    def test_blocks_destructive_and_injections(self) -> None:
        bad_queries = [
            "",
            "   ",
            "DROP TABLE mijozlar;",
            "DELETE FROM mijozlar WHERE id = 1;",
            "UPDATE mijozlar SET shahar = 'X';",
            "INSERT INTO mijozlar VALUES (99, 'A', 'B', 20, '2026-01-01');",
            "ALTER TABLE mijozlar ADD COLUMN x TEXT;",
            "CREATE TABLE hacked (id INT);",
            "REPLACE INTO mijozlar VALUES (1, 'A', 'B', 20, '2026-01-01');",
            "TRUNCATE TABLE mijozlar;",
            "SELECT * FROM mijozlar; DROP TABLE mijozlar;",
            "SELECT * FROM mijozlar; SELECT * FROM buyurtmalar;",
            "SELECT * FROM mijozlar -- comment",
            "SELECT * FROM mijozlar /* hidden */",
            "SELECT * FROM mijozlar */",
            "PRAGMA table_info(mijozlar);",
            "ATTACH DATABASE 'x.db' AS x;",
            "DETACH DATABASE x;",
            "VACUUM;",
            "REINDEX;",
            "EXPLAIN SELECT * FROM mijozlar;",
            "SELECT load_extension('evil.so');",
        ]
        for q in bad_queries:
            res = validate_sql(q)
            self.assertFalse(res.is_safe, f"Should have blocked: {q}")


if __name__ == "__main__":
    unittest.main()
