import unittest

import numpy as np

from draftrace.provider import FakeModelProvider
from draftrace.spec_decode import SpeculativeDecoder, StepResult


class TestSpeculativeDecoderConstruction(unittest.TestCase):
    def test_rejects_mismatched_vocab_sizes(self):
        draft = FakeModelProvider(vocab_size=5)
        target = FakeModelProvider(vocab_size=6)
        with self.assertRaises(ValueError):
            SpeculativeDecoder(draft, target, k=3)

    def test_rejects_non_positive_k(self):
        draft = FakeModelProvider(vocab_size=5)
        target = FakeModelProvider(vocab_size=5)
        with self.assertRaises(ValueError):
            SpeculativeDecoder(draft, target, k=0)


class TestSpeculativeDecoderStep(unittest.TestCase):
    def test_identical_draft_and_target_accepts_everything_and_gets_a_bonus(self):
        draft = FakeModelProvider(vocab_size=8, seed=0)
        target = FakeModelProvider(vocab_size=8, seed=0)
        decoder = SpeculativeDecoder(draft, target, k=4)

        result = decoder.step(np.array([1, 2, 3]))

        self.assertIsInstance(result, StepResult)
        self.assertEqual(result.proposed, (4, 1, 7, 7))
        self.assertEqual(result.accepted, result.proposed)
        self.assertIsNone(result.correction)
        self.assertEqual(result.bonus, 4)
        self.assertTrue(result.all_accepted)
        self.assertEqual(result.new_tokens, (4, 1, 7, 7, 4))

    def test_disagreeing_target_rejects_at_first_mismatch(self):
        draft = FakeModelProvider(vocab_size=8, seed=0)
        target = FakeModelProvider(vocab_size=8, seed=5)
        decoder = SpeculativeDecoder(draft, target, k=4)

        result = decoder.step(np.array([1, 2, 3]))

        self.assertEqual(result.proposed, (4, 1, 7, 7))
        self.assertEqual(result.accepted, ())
        self.assertEqual(result.correction, 0)
        self.assertIsNone(result.bonus)
        self.assertFalse(result.all_accepted)
        self.assertEqual(result.new_tokens, (0,))

    def test_proposes_exactly_k_tokens_regardless_of_outcome(self):
        draft = FakeModelProvider(vocab_size=8, seed=0)
        target = FakeModelProvider(vocab_size=8, seed=5)
        decoder = SpeculativeDecoder(draft, target, k=4)

        result = decoder.step(np.array([1, 2, 3]))

        self.assertEqual(len(result.proposed), 4)

    def test_acceptance_counts_tracked_across_steps(self):
        draft = FakeModelProvider(vocab_size=8, seed=0)
        target = FakeModelProvider(vocab_size=8, seed=0)
        decoder = SpeculativeDecoder(draft, target, k=4)

        tokens = np.array([1, 2, 3])
        first = decoder.step(tokens)
        tokens = np.concatenate([tokens, first.new_tokens])
        decoder.step(tokens)

        self.assertEqual(decoder.num_proposed, 8)
        self.assertEqual(decoder.num_accepted, 8)
        self.assertEqual(decoder.acceptance_rate, 1.0)

    def test_acceptance_rate_is_zero_before_any_step(self):
        draft = FakeModelProvider(vocab_size=8, seed=0)
        target = FakeModelProvider(vocab_size=8, seed=0)
        decoder = SpeculativeDecoder(draft, target, k=4)
        self.assertEqual(decoder.acceptance_rate, 0.0)

    def test_acceptance_rate_reflects_partial_rejection(self):
        draft = FakeModelProvider(vocab_size=8, seed=0)
        target = FakeModelProvider(vocab_size=8, seed=5)
        decoder = SpeculativeDecoder(draft, target, k=4)

        decoder.step(np.array([1, 2, 3]))

        self.assertEqual(decoder.num_proposed, 4)
        self.assertEqual(decoder.num_accepted, 0)
        self.assertEqual(decoder.acceptance_rate, 0.0)


class TestSpeculativeDecoderGenerate(unittest.TestCase):
    def test_generate_returns_exactly_the_requested_number_of_new_tokens(self):
        draft = FakeModelProvider(vocab_size=8, seed=0)
        target = FakeModelProvider(vocab_size=8, seed=5)
        decoder = SpeculativeDecoder(draft, target, k=4)

        prompt = np.array([1, 2, 3])
        tokens, history = decoder.generate(prompt, max_new_tokens=6)

        self.assertEqual(tokens.shape[0], prompt.shape[0] + 6)
        np.testing.assert_array_equal(tokens[:3], prompt)
        self.assertGreaterEqual(len(history), 1)

    def test_generate_with_full_acceptance_needs_fewer_steps(self):
        draft = FakeModelProvider(vocab_size=8, seed=0)
        target = FakeModelProvider(vocab_size=8, seed=0)
        decoder = SpeculativeDecoder(draft, target, k=4)

        prompt = np.array([1, 2, 3])
        tokens, history = decoder.generate(prompt, max_new_tokens=6)

        self.assertEqual(tokens.shape[0], prompt.shape[0] + 6)
        # Every step accepts all k=4 proposals plus a bonus token (5 new
        # tokens per step), so 6 new tokens take only two steps.
        self.assertEqual(len(history), 2)

    def test_generate_rejects_non_positive_max_new_tokens(self):
        draft = FakeModelProvider(vocab_size=8, seed=0)
        target = FakeModelProvider(vocab_size=8, seed=0)
        decoder = SpeculativeDecoder(draft, target, k=4)
        with self.assertRaises(ValueError):
            decoder.generate(np.array([1, 2, 3]), max_new_tokens=0)


if __name__ == "__main__":
    unittest.main()
