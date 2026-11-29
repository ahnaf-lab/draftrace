import unittest

import numpy as np

from draftrace.model import CharTransformer, draft_config
from draftrace.tokenizer import CharTokenizer
from draftrace.train import train_model

CORPUS = "the quick brown fox jumps over the lazy dog many times in a row"


class TestTrainModel(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharTokenizer(CORPUS)
        self.token_ids = np.array(self.tokenizer.encode(CORPUS))

    def _train(self, seed):
        config = draft_config(self.tokenizer.vocab_size, max_seq_len=17)
        model = CharTransformer(config, seed=seed)
        losses = train_model(model, self.token_ids, seed=seed, steps=40, seq_len=16)
        return model, losses

    def test_loss_decreases(self):
        _, losses = self._train(seed=0)
        self.assertLess(np.mean(losses[-5:]), np.mean(losses[:5]))

    def test_same_seed_is_fully_deterministic(self):
        _, losses_a = self._train(seed=7)
        _, losses_b = self._train(seed=7)
        self.assertEqual(losses_a, losses_b)

    def test_different_seed_changes_training_trajectory(self):
        _, losses_a = self._train(seed=7)
        _, losses_b = self._train(seed=8)
        self.assertNotEqual(losses_a, losses_b)

    def test_corpus_shorter_than_window_raises(self):
        config = draft_config(self.tokenizer.vocab_size, max_seq_len=4)
        model = CharTransformer(config, seed=0)
        with self.assertRaises(ValueError):
            train_model(model, self.token_ids[:3], seed=0, steps=1, seq_len=4)


if __name__ == "__main__":
    unittest.main()
