"""Deterministic training loop for a CharTransformer.

Every source of randomness (weight init, inside model.__init__, and the
order in which training windows are sampled here) is driven by an
explicit seed, so training the same model config on the same text with
the same seed always produces the same loss curve.
"""
from __future__ import annotations

from typing import List

import numpy as np

from draftrace.model import CharTransformer
from draftrace.nn import softmax_cross_entropy
from draftrace.optim import Adam


def train_model(
    model: CharTransformer,
    token_ids: np.ndarray,
    seed: int,
    steps: int,
    seq_len: int,
    lr: float = 5e-3,
) -> List[float]:
    if len(token_ids) <= seq_len:
        raise ValueError("corpus must have more tokens than seq_len")

    rng = np.random.default_rng(seed)
    optimizer = Adam(lr=lr)
    losses: List[float] = []

    n = len(token_ids)
    for _ in range(steps):
        start = int(rng.integers(0, n - seq_len - 1))
        window = token_ids[start : start + seq_len + 1]
        x, y = window[:-1], window[1:]

        logits = model.forward(x)
        loss, dlogits = softmax_cross_entropy(logits, y)
        model.backward(dlogits)
        optimizer.step(model.named_parameters())

        losses.append(float(loss))

    return losses
