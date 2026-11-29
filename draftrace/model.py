"""Tiny decoder-only char-transformer, assembled from draftrace.nn modules.

Two sizes are provided as presets: DRAFT_CONFIG (fast, shallow) and
TARGET_CONFIG (larger, more accurate). Speculative decoding (a later
milestone) proposes tokens with the draft model and verifies them with
the target model.

Two ways to run a forward pass are provided. ``forward`` recomputes
attention over a whole sequence at once and supports ``backward``, so it is
used for training. ``forward_step`` plus a ``KVCache`` from ``init_cache``
instead consume one new token at a time, reusing cached keys/values from
every earlier position; this is the incremental decoding path speculative
decoding will drive, and it works identically for both the draft and the
target model since both are the same ``CharTransformer`` class.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from draftrace.kv_cache import KVCache
from draftrace.nn import Embedding, LayerNorm, Linear, TransformerBlock


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    max_seq_len: int


def draft_config(vocab_size: int, max_seq_len: int = 64) -> ModelConfig:
    """Small, fast configuration used as the speculative draft model."""
    return ModelConfig(
        vocab_size=vocab_size,
        d_model=16,
        n_layers=1,
        n_heads=2,
        d_ff=32,
        max_seq_len=max_seq_len,
    )


def target_config(vocab_size: int, max_seq_len: int = 64) -> ModelConfig:
    """Larger, slower configuration used as the verifying target model."""
    return ModelConfig(
        vocab_size=vocab_size,
        d_model=32,
        n_layers=3,
        n_heads=4,
        d_ff=64,
        max_seq_len=max_seq_len,
    )


class CharTransformer:
    """A causal character-level transformer with manual forward/backward."""

    def __init__(self, config: ModelConfig, seed: int):
        self.config = config
        rng = np.random.default_rng(seed)

        self.tok_emb = Embedding(config.vocab_size, config.d_model, rng)
        self.pos_emb = Embedding(config.max_seq_len, config.d_model, rng)
        self.blocks = [
            TransformerBlock(config.d_model, config.n_heads, config.d_ff, rng)
            for _ in range(config.n_layers)
        ]
        self.ln_f = LayerNorm(config.d_model)
        self.lm_head = Linear(config.d_model, config.vocab_size, rng)

        self._pos_idx = None

    def _all_modules(self):
        modules = [self.tok_emb, self.pos_emb, self.ln_f, self.lm_head]
        for block in self.blocks:
            modules.extend(block.modules())
        return modules

    def named_parameters(self):
        """Yield (name, param_array, grad_array) for every learnable tensor."""
        for mi, module in enumerate(self._all_modules()):
            for key in module.params:
                yield f"{type(module).__name__}.{mi}.{key}", module.params[key], module.grads[key]

    def forward(self, token_ids: np.ndarray) -> np.ndarray:
        """token_ids: (T,) int array. Returns logits of shape (T, vocab_size)."""
        t = token_ids.shape[0]
        if t > self.config.max_seq_len:
            raise ValueError(f"sequence length {t} exceeds max_seq_len {self.config.max_seq_len}")

        self._pos_idx = np.arange(t)
        x = self.tok_emb.forward(token_ids) + self.pos_emb.forward(self._pos_idx)
        for block in self.blocks:
            x = block.forward(x)
        x = self.ln_f.forward(x)
        return self.lm_head.forward(x)

    def backward(self, dlogits: np.ndarray) -> None:
        """dlogits: (T, vocab_size) gradient of the loss w.r.t. forward's output."""
        dx = self.lm_head.backward(dlogits)
        dx = self.ln_f.backward(dx)
        for block in reversed(self.blocks):
            dx = block.backward(dx)
        self.tok_emb.backward(dx)
        self.pos_emb.backward(dx)

    def init_cache(self) -> KVCache:
        """A fresh, empty KV cache sized for this model's configuration."""
        return KVCache(
            n_layers=len(self.blocks),
            n_heads=self.config.n_heads,
            d_head=self.config.d_model // self.config.n_heads,
            max_seq_len=self.config.max_seq_len,
        )

    def forward_step(self, token_id: int, cache: KVCache) -> np.ndarray:
        """Consume one new token, growing `cache` by one position.

        Returns logits of shape (vocab_size,) for the position just
        consumed -- the same row `forward` would produce at that position,
        but computed by attending only the new token's query against
        cached keys/values instead of recomputing the whole prefix.
        """
        pos = cache.length
        if pos >= self.config.max_seq_len:
            raise ValueError(
                f"sequence length {pos + 1} exceeds max_seq_len {self.config.max_seq_len}"
            )

        x = self.tok_emb.apply(np.array([token_id])) + self.pos_emb.apply(np.array([pos]))
        for layer_idx, block in enumerate(self.blocks):
            x = block.forward_step(x, cache, layer_idx)
        cache.advance()

        x = self.ln_f.apply(x)
        return self.lm_head.apply(x)[0]
