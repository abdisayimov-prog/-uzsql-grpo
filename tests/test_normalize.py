"""Unit tests for Uzbek normalization, transliteration, and noise augmentation."""

from __future__ import annotations

import random
import unittest

from src.uz_utils.noise import inject_apostrophe_noise, inject_typo_noise
from src.uz_utils.normalize import detect_script, normalize_uzbek
from src.uz_utils.translit import cyrillic_to_latin, latin_to_cyrillic


class TestUzUtils(unittest.TestCase):
    def test_normalize_apostrophes_and_spaces(self) -> None:
        raw = "  O‘zbekiston   va   gʻolib   mijozlar’  "
        self.assertEqual(normalize_uzbek(raw), "O'zbekiston va g'olib mijozlar'")
        self.assertEqual(normalize_uzbek("o''zbek"), "o'zbek")
        self.assertEqual(normalize_uzbek(""), "")
        self.assertEqual(normalize_uzbek("  TOSHKENT  ", lowercase=True), "toshkent")

    def test_detect_script(self) -> None:
        self.assertEqual(detect_script("Toshkent shahri"), "latin")
        self.assertEqual(detect_script("Тошкент шаҳри"), "cyrillic")
        self.assertEqual(detect_script("Toshkent шаҳри"), "mixed")
        self.assertEqual(detect_script("12345 !?"), "unknown")

    def test_latin_cyrillic_roundtrip_basics(self) -> None:
        cyr = latin_to_cyrillic("Samarqand shahridagi mijozlar")
        self.assertIn("Самарқанд", cyr)
        self.assertIn("мижозлар", cyr)
        lat = cyrillic_to_latin("Ўзбекистон")
        self.assertEqual(lat, "O'zbekiston")
        self.assertEqual(cyrillic_to_latin("Етказилган"), "Yetkazilgan")

    def test_noise_preserves_sql_identifiers_and_literals(self) -> None:
        rng = random.Random(7)
        q = "jami_summa va `narx` hamda 'Toshkent' 5000 bo'yicha o'rtacha qiymat"
        noisy = inject_typo_noise(q, prob=0.9, rng=rng)
        self.assertIn("jami_summa", noisy)
        self.assertIn("`narx`", noisy)
        self.assertIn("'Toshkent'", noisy)
        self.assertIn("5000", noisy)
        # Ensure apostrophe noise alters at least one apostrophe over multiple deterministic draws
        variants = {inject_apostrophe_noise("o'rtacha narx", rng=random.Random(s)) for s in range(10)}
        self.assertTrue(any("'" not in v for v in variants))


if __name__ == "__main__":
    unittest.main()
