import unittest

import numpy as np

from draftrace.model import CharTransformer, draft_config
from draftrace.provider import FakeModelProvider, ModelProvider, NumpyModelProvider


class TestFakeModelProvider(unittest.TestCase):
    def test_is_a_model_provider(self):
        provider = FakeModelProvider(vocab_size=5)
        self.assertIsInstance(provider, ModelProvider)

    def test_logits_shape(self):
        provider = FakeModelProvider(vocab_size=5)
        logits = provider.logits(np.array([0, 1, 2]))
        self.assertEqual(logits.shape, (3, 5))

    def test_deterministic_across_calls(self):
        provider = FakeModelProvider(vocab_size=5, seed=3)
        tokens = np.array([1, 2, 3])
        first = provider.logits(tokens)
        second = provider.logits(tokens)
        self.assertTrue(np.array_equal(first, second))

    def test_no_live_network_or_weights_involved(self):
        provider = FakeModelProvider(vocab_size=4, seed=1)
        self.assertFalse(hasattr(provider, "_model"))


class TestNumpyModelProvider(unittest.TestCase):
    def test_wraps_char_transformer_logits(self):
        config = draft_config(vocab_size=6, max_seq_len=16)
        model = CharTransformer(config, seed=0)
        provider = NumpyModelProvider(model)

        tokens = np.array([0, 1, 2])
        expected = model.forward(tokens)
        actual = provider.logits(tokens)

        self.assertTrue(np.array_equal(expected, actual))
        self.assertEqual(provider.vocab_size, 6)


if __name__ == "__main__":
    unittest.main()
