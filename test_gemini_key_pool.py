import os
import unittest
from unittest.mock import patch

from gemini_key_pool import GeminiKeyPool


class GeminiKeyPoolTests(unittest.TestCase):
    def test_round_robin_rotates_starting_key(self):
        pool = GeminiKeyPool(["k1", "k2", "k3"])
        self.assertEqual(pool.candidates(), ["k1", "k2", "k3"])
        self.assertEqual(pool.candidates(), ["k2", "k3", "k1"])
        self.assertEqual(pool.candidates(), ["k3", "k1", "k2"])

    def test_duplicate_and_blank_keys_are_removed(self):
        pool = GeminiKeyPool(["k1", "", "k1", "  ", "k2"])
        self.assertEqual(pool.size, 2)

    def test_cooling_key_is_skipped(self):
        pool = GeminiKeyPool(["k1", "k2", "k3"])
        pool.cool_down("k1", 30, now=100)
        self.assertEqual(pool.candidates(now=101), ["k2", "k3"])

    def test_expired_cooldown_makes_key_available(self):
        pool = GeminiKeyPool(["k1", "k2"])
        pool.cool_down("k1", 10, now=100)
        self.assertEqual(pool.cooldown_remaining("k1", now=111), 0)
        self.assertIn("k1", pool.candidates(now=111))

    def test_all_cooling_keys_are_skipped(self):
        pool = GeminiKeyPool(["k1", "k2"])
        pool.cool_down("k1", 30, now=100)
        pool.cool_down("k2", 30, now=100)
        self.assertEqual(pool.candidates(now=101), [])

    def test_service_cooldown_pauses_the_whole_pool(self):
        pool = GeminiKeyPool(["k1", "k2"])
        pool.cool_down_service(8, now=100)
        self.assertEqual(pool.candidates(now=101), [])
        self.assertEqual(pool.service_cooldown_remaining(now=101), 7)
        self.assertEqual(pool.candidates(now=109), ["k2", "k1"])

    def test_environment_accepts_comma_and_newline_separated_keys(self):
        with patch.dict(os.environ, {
            "GEMINI_API_KEYS": "k1,k2,\nk3",
            "GEMINI_API_KEY": "k4",
        }, clear=True):
            pool = GeminiKeyPool.from_environment()
        self.assertEqual(pool.size, 4)
        self.assertEqual(pool.candidates(), ["k1", "k2", "k3", "k4"])

    def test_legacy_single_key_remains_supported(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "legacy"}, clear=True):
            pool = GeminiKeyPool.from_environment()
        self.assertEqual(pool.candidates(), ["legacy"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
