import unittest

import numpy as np

from draftrace.benchmark import (
    BenchmarkReport,
    DecodeStats,
    format_report,
    run_benchmark,
    speculative_generate,
    vanilla_generate,
)
from draftrace.provider import FakeModelProvider
from draftrace.spec_decode import SpeculativeDecoder


class TestVanillaGenerate(unittest.TestCase):
    def test_pays_one_target_call_per_token(self):
        target = FakeModelProvider(vocab_size=8, seed=0)
        tokens, stats = vanilla_generate(target, np.array([1, 2, 3]), max_new_tokens=10)

        self.assertEqual(stats.num_tokens, 10)
        self.assertEqual(stats.target_calls, 10)
        self.assertEqual(tokens.shape[0], 13)

    def test_deterministic_tokens_for_same_provider_and_prompt(self):
        target_a = FakeModelProvider(vocab_size=8, seed=0)
        target_b = FakeModelProvider(vocab_size=8, seed=0)

        tokens_a, _ = vanilla_generate(target_a, np.array([1, 2, 3]), max_new_tokens=10)
        tokens_b, _ = vanilla_generate(target_b, np.array([1, 2, 3]), max_new_tokens=10)

        np.testing.assert_array_equal(tokens_a, tokens_b)

    def test_rejects_non_positive_max_new_tokens(self):
        target = FakeModelProvider(vocab_size=8, seed=0)
        with self.assertRaises(ValueError):
            vanilla_generate(target, np.array([1, 2, 3]), max_new_tokens=0)


class TestSpeculativeGenerate(unittest.TestCase):
    def test_pays_one_target_call_per_round_not_per_token(self):
        draft = FakeModelProvider(vocab_size=8, seed=0)
        target = FakeModelProvider(vocab_size=8, seed=0)
        decoder = SpeculativeDecoder(draft, target, k=4)

        tokens, stats = speculative_generate(decoder, np.array([1, 2, 3]), max_new_tokens=20)

        self.assertEqual(stats.num_tokens, 20)
        self.assertEqual(tokens.shape[0], 23)
        # Identical draft/target accepts every proposal plus a bonus token
        # each round (k=4 proposed + 1 bonus = 5 tokens/round), so far fewer
        # rounds than tokens are needed.
        self.assertLess(stats.target_calls, 20)
        self.assertEqual(stats.target_calls, 4)


class TestRunBenchmark(unittest.TestCase):
    def test_full_agreement_gives_fewer_target_calls(self):
        draft = FakeModelProvider(vocab_size=8, seed=0)
        target = FakeModelProvider(vocab_size=8, seed=0)

        report = run_benchmark(draft, target, np.array([1, 2, 3]), max_new_tokens=20, k=4)

        self.assertIsInstance(report, BenchmarkReport)
        self.assertEqual(report.vanilla.target_calls, 20)
        self.assertLess(report.speculative.target_calls, report.vanilla.target_calls)
        self.assertEqual(report.acceptance_rate, 1.0)
        # Real wall-clock timing is noisy for computations this cheap, but
        # the speedup figure itself must always be derived from the
        # measured tokens/sec, never negative or undefined.
        self.assertGreaterEqual(report.speedup, 0.0)

    def test_speedup_is_the_ratio_of_measured_tokens_per_second(self):
        report = BenchmarkReport(
            vanilla=DecodeStats(num_tokens=40, target_calls=40, elapsed_seconds=1.0),
            speculative=DecodeStats(num_tokens=40, target_calls=10, elapsed_seconds=0.25),
            acceptance_rate=0.9,
            k=4,
        )

        # vanilla: 40 tok/s, speculative: 160 tok/s -> 4x speedup.
        self.assertAlmostEqual(report.speedup, 4.0)

    def test_disagreeing_models_still_make_progress_and_produce_a_valid_report(self):
        draft = FakeModelProvider(vocab_size=8, seed=0)
        target = FakeModelProvider(vocab_size=8, seed=5)

        report = run_benchmark(draft, target, np.array([1, 2, 3]), max_new_tokens=15, k=4)

        self.assertEqual(report.vanilla.num_tokens, 15)
        self.assertEqual(report.speculative.num_tokens, 15)
        self.assertGreaterEqual(report.acceptance_rate, 0.0)
        self.assertLessEqual(report.acceptance_rate, 1.0)
        self.assertGreaterEqual(report.speculative.target_calls, 1)


class TestDecodeStats(unittest.TestCase):
    def test_tokens_per_second_from_elapsed_time(self):
        stats = DecodeStats(num_tokens=100, target_calls=10, elapsed_seconds=2.0)
        self.assertEqual(stats.tokens_per_second, 50.0)

    def test_zero_elapsed_time_reports_infinite_rate_without_dividing_by_zero(self):
        stats = DecodeStats(num_tokens=100, target_calls=10, elapsed_seconds=0.0)
        self.assertEqual(stats.tokens_per_second, float("inf"))


class TestFormatReport(unittest.TestCase):
    def test_includes_both_strategies_and_speedup(self):
        report = BenchmarkReport(
            vanilla=DecodeStats(num_tokens=40, target_calls=40, elapsed_seconds=1.0),
            speculative=DecodeStats(num_tokens=40, target_calls=10, elapsed_seconds=0.5),
            acceptance_rate=0.75,
            k=4,
        )

        text = format_report(report)

        self.assertIn("vanilla:", text)
        self.assertIn("speculative:", text)
        self.assertIn("speedup:", text)
        self.assertIn("acceptance=0.75", text)


if __name__ == "__main__":
    unittest.main()
