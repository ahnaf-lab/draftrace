import unittest

import numpy as np

from draftrace.kv_cache import KVCache


class TestKVCache(unittest.TestCase):
    def test_starts_empty(self):
        cache = KVCache(n_layers=2, n_heads=2, d_head=4, max_seq_len=8)
        self.assertEqual(cache.length, 0)

    def test_append_and_get_grows_by_one(self):
        cache = KVCache(n_layers=1, n_heads=2, d_head=3, max_seq_len=4)
        k_new = np.arange(2 * 3, dtype=float).reshape(2, 1, 3)
        v_new = -k_new

        k, v = cache.append_and_get(layer_idx=0, k_new=k_new, v_new=v_new)
        self.assertEqual(k.shape, (2, 1, 3))
        self.assertTrue(np.array_equal(k, k_new))
        self.assertTrue(np.array_equal(v, v_new))

        cache.advance()
        self.assertEqual(cache.length, 1)

        k2_new = np.ones((2, 1, 3))
        k, v = cache.append_and_get(layer_idx=0, k_new=k2_new, v_new=k2_new)
        self.assertEqual(k.shape, (2, 2, 3))
        # the first position's key is still there, unmodified by the second append
        self.assertTrue(np.array_equal(k[:, 0, :], k_new[:, 0, :]))
        self.assertTrue(np.array_equal(k[:, 1, :], k2_new[:, 0, :]))

    def test_layers_are_independent(self):
        cache = KVCache(n_layers=2, n_heads=1, d_head=2, max_seq_len=4)
        layer0 = np.array([[1.0, 2.0]]).reshape(1, 1, 2)
        layer1 = np.array([[9.0, 9.0]]).reshape(1, 1, 2)

        k0, _ = cache.append_and_get(0, layer0, layer0)
        k1, _ = cache.append_and_get(1, layer1, layer1)

        self.assertFalse(np.array_equal(k0, k1))

    def test_raises_when_full(self):
        cache = KVCache(n_layers=1, n_heads=1, d_head=1, max_seq_len=1)
        one = np.zeros((1, 1, 1))
        cache.append_and_get(0, one, one)
        cache.advance()
        with self.assertRaises(ValueError):
            cache.append_and_get(0, one, one)

    def test_reset_clears_length(self):
        cache = KVCache(n_layers=1, n_heads=1, d_head=1, max_seq_len=4)
        one = np.zeros((1, 1, 1))
        cache.append_and_get(0, one, one)
        cache.advance()
        self.assertEqual(cache.length, 1)
        cache.reset()
        self.assertEqual(cache.length, 0)


if __name__ == "__main__":
    unittest.main()
