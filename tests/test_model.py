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


class TestKVCacheDecoding(unittest.TestCase):
    def test_incremental_matches_full_forward(self):
        config = draft_config(vocab_size=11, max_seq_len=20)
        model = CharTransformer(config, seed=7)
        tokens = np.array([1, 2, 3, 4, 5, 6, 7])

        full_logits = model.forward(tokens)

        cache = model.init_cache()
        step_logits = np.stack([model.forward_step(int(t), cache) for t in tokens])

        np.testing.assert_allclose(full_logits, step_logits, atol=1e-10)

    def test_incremental_matches_full_forward_for_target_config(self):
        config = target_config(vocab_size=9, max_seq_len=16)
        model = CharTransformer(config, seed=3)
        tokens = np.array([0, 3, 5, 2, 8, 1])

        full_logits = model.forward(tokens)

        cache = model.init_cache()
        step_logits = np.stack([model.forward_step(int(t), cache) for t in tokens])

        np.testing.assert_allclose(full_logits, step_logits, atol=1e-10)

    def test_cache_length_tracks_tokens_consumed(self):
        config = draft_config(vocab_size=6, max_seq_len=8)
        model = CharTransformer(config, seed=0)
        cache = model.init_cache()

        for i, token in enumerate([1, 2, 3]):
            model.forward_step(token, cache)
            self.assertEqual(cache.length, i + 1)

    def test_forward_step_raises_past_max_seq_len(self):
        config = draft_config(vocab_size=6, max_seq_len=2)
        model = CharTransformer(config, seed=0)
        cache = model.init_cache()
        model.forward_step(0, cache)
        model.forward_step(1, cache)
        with self.assertRaises(ValueError):
            model.forward_step(2, cache)

    def test_draft_and_target_use_independent_caches(self):
        """Both model sizes drive the same incremental decoding API, each
        with its own cache sized to its own architecture."""
        draft = CharTransformer(draft_config(vocab_size=7, max_seq_len=8), seed=1)
        target = CharTransformer(target_config(vocab_size=7, max_seq_len=8), seed=1)

        draft_cache = draft.init_cache()
        target_cache = target.init_cache()

        for token in [1, 2, 3]:
            draft.forward_step(token, draft_cache)
            target.forward_step(token, target_cache)

        self.assertEqual(draft_cache.length, 3)
        self.assertEqual(target_cache.length, 3)
        self.assertNotEqual(draft_cache.n_layers, target_cache.n_layers)


if __name__ == "__main__":
    unittest.main()
