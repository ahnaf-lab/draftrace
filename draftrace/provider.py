"""Provider interface that hides a model's implementation behind one method.

Speculative decoding (a later milestone) needs to swap between a fast
draft model and a slower target model without caring how either produces
logits. Everything that consumes a model — the decoding loop, the TUI,
the benchmark — should depend only on this interface, never on
CharTransformer directly. Tests exercise that consuming code against
FakeModelProvider, a deterministic stand-in with no training involved.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from draftrace.model import CharTransformer


class ModelProvider(ABC):
    """Produces next-token logits for a sequence of token ids."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Number of distinct tokens this provider can predict."""

    @abstractmethod
    def logits(self, token_ids: np.ndarray) -> np.ndarray:
        """Return logits of shape (T, vocab_size), one row per input position."""


class NumpyModelProvider(ModelProvider):
    """Wraps a trained (or freshly initialized) CharTransformer."""

    def __init__(self, model: CharTransformer):
        self._model = model

    @property
    def vocab_size(self) -> int:
        return self._model.config.vocab_size

    def logits(self, token_ids: np.ndarray) -> np.ndarray:
        return self._model.forward(token_ids)


class FakeModelProvider(ModelProvider):
    """Deterministic stand-in for tests: logits depend only on token ids.

    No weights, no training, no numpy model underneath — just a fixed
    function of the input, so code that depends on ModelProvider can be
    tested without paying for real training.
    """

    def __init__(self, vocab_size: int, seed: int = 0):
        self._vocab_size = vocab_size
        self._seed = seed

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def logits(self, token_ids: np.ndarray) -> np.ndarray:
        token_ids = np.asarray(token_ids)
        t = token_ids.shape[0]
        rows = np.arange(t).reshape(-1, 1)
        cols = np.arange(self._vocab_size).reshape(1, -1)
        # Deterministic function of (position, token id, column) — no RNG state.
        return np.sin((rows + 1) * (token_ids.reshape(-1, 1) + self._seed + 1) + cols * 0.5)
