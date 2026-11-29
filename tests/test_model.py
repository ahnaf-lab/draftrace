import unittest

import numpy as np

from draftrace.model import CharTransformer, draft_config, target_config


class TestModelConfigs(unittest.TestCase):
    def test_target_is_larger_than_draft(self):
        draft = draft_config(vocab_size=20)
        target = target_config(vocab_size=20)
        self.assertLess(draft.d_model, target.d_model)
        self.assertLessEqual(draft.n_layers, target.n_layers)

    def test_forward_shape(self):
        config = draft_config(vocab_size=10, max_seq_len=16)
        model = CharTransformer(config, seed=0)
        tokens = np.array([1, 2, 3, 4, 5])
        logits = model.forward(tokens)
        self.assertEqual(logits.shape, (5, 10))

    def test_same_seed_gives_identical_weights(self):
        config = draft_config(vocab_size=8, max_seq_len=16)
        model_a = CharTransformer(config, seed=99)
        model_b = CharTransformer(config, seed=99)
        for (_, pa, _), (_, pb, _) in zip(model_a.named_parameters(), model_b.named_parameters()):
            self.assertTrue(np.array_equal(pa, pb))

    def test_different_seed_gives_different_weights(self):
        config = draft_config(vocab_size=8, max_seq_len=16)
        model_a = CharTransformer(config, seed=1)
        model_b = CharTransformer(config, seed=2)
        params_a = [p.copy() for _, p, _ in model_a.named_parameters()]
        params_b = [p.copy() for _, p, _ in model_b.named_parameters()]
        self.assertFalse(all(np.array_equal(a, b) for a, b in zip(params_a, params_b)))

    def test_sequence_too_long_raises(self):
        config = draft_config(vocab_size=8, max_seq_len=4)
        model = CharTransformer(config, seed=0)
        with self.assertRaises(ValueError):
            model.forward(np.array([0, 1, 2, 3, 4, 5]))


if __name__ == "__main__":
    unittest.main()
