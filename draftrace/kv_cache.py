"""From-scratch key/value cache for incremental (one-token-at-a-time) decoding.

Without a cache, producing logits for a growing sequence means re-running the
full attention forward pass over every previous token each time a new one is
appended: O(T) work per new token, O(T^2) total for a sequence of length T.
A ``KVCache`` instead remembers each transformer layer's key and value
projections for every position already seen, so advancing by one token only
computes that one token's keys/values and attends them against the cached
history: O(1) new work per step.

The cache is a plain data structure keyed by layer index; it carries no model
weights or architecture assumptions beyond shape. That is what lets the same
``KVCache`` class back both the draft model's and the target model's
incremental forward passes in ``draftrace.model.CharTransformer`` --
``CharTransformer.init_cache`` sizes one to whichever config built it, and
``CharTransformer.forward_step`` is the only code that reads or writes it.
"""
from __future__ import annotations

import numpy as np


class KVCache:
    """Growable per-layer key/value store for one decoding sequence.

    Shapes are fixed at construction time: ``n_layers`` transformer blocks,
    each with ``n_heads`` attention heads of size ``d_head``, and room for at
    most ``max_seq_len`` tokens. ``length`` tracks how many positions have
    been fully written (i.e. finished a call to ``append_and_get`` for every
    layer and then been committed with ``advance``).
    """

    def __init__(self, n_layers: int, n_heads: int, d_head: int, max_seq_len: int):
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_head = d_head
        self.max_seq_len = max_seq_len
        self.length = 0
        self._k = np.zeros((n_layers, n_heads, max_seq_len, d_head))
        self._v = np.zeros((n_layers, n_heads, max_seq_len, d_head))

    def append_and_get(self, layer_idx: int, k_new: np.ndarray, v_new: np.ndarray):
        """Store one new token's key/value for ``layer_idx`` and return the
        full cached history for that layer, including the token just stored.

        ``k_new``/``v_new`` are shaped ``(n_heads, 1, d_head)`` -- a single
        new position. The returned arrays are shaped
        ``(n_heads, length + 1, d_head)``.
        """
        if self.length >= self.max_seq_len:
            raise ValueError(f"KV cache is full (max_seq_len={self.max_seq_len})")
        t = self.length
        self._k[layer_idx, :, t, :] = k_new[:, 0, :]
        self._v[layer_idx, :, t, :] = v_new[:, 0, :]
        return self._k[layer_idx, :, : t + 1, :], self._v[layer_idx, :, : t + 1, :]

    def advance(self) -> None:
        """Commit the token just written across all layers, growing length by one."""
        self.length += 1

    def reset(self) -> None:
        """Forget all cached positions so the cache can be reused for a new sequence."""
        self.length = 0
