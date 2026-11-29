"""Minimal neural network building blocks, implemented from scratch in numpy.

Every module exposes the same tiny contract used by draftrace.model:

- ``params``: dict of learnable numpy arrays.
- ``grads``: dict with the same keys, accumulated by ``backward``.
- ``forward(x) -> out``: caches whatever is needed for the backward pass.
- ``backward(dout) -> dx``: fills ``grads`` in place and returns dL/dx.

There is no autodiff here; every backward pass is a hand-derived gradient,
which is why ``tests/test_nn_gradcheck.py`` checks each one numerically.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-5


class Linear:
    def __init__(self, d_in: int, d_out: int, rng: np.random.Generator):
        scale = 1.0 / np.sqrt(d_in)
        self.params = {
            "W": rng.uniform(-scale, scale, size=(d_in, d_out)),
            "b": np.zeros(d_out),
        }
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._x = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, dout: np.ndarray) -> np.ndarray:
        x = self._x
        self.grads["W"][...] = x.T @ dout
        self.grads["b"][...] = dout.sum(axis=0)
        return dout @ self.params["W"].T

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Forward with no backward-pass caching, for cached-decoding steps."""
        return x @ self.params["W"] + self.params["b"]


class LayerNorm:
    def __init__(self, d_model: int):
        self.params = {"gamma": np.ones(d_model), "beta": np.zeros(d_model)}
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        std = np.sqrt(var + EPS)
        xhat = (x - mean) / std
        self._cache = (xhat, std)
        return xhat * self.params["gamma"] + self.params["beta"]

    def backward(self, dout: np.ndarray) -> np.ndarray:
        xhat, std = self._cache
        gamma = self.params["gamma"]
        d = xhat.shape[-1]
        self.grads["gamma"][...] = (dout * xhat).sum(axis=0)
        self.grads["beta"][...] = dout.sum(axis=0)
        dxhat = dout * gamma
        dx = (
            dxhat
            - dxhat.mean(axis=-1, keepdims=True)
            - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)
        ) / std
        return dx

    def apply(self, x: np.ndarray) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        xhat = (x - mean) / np.sqrt(var + EPS)
        return xhat * self.params["gamma"] + self.params["beta"]


class Embedding:
    def __init__(self, vocab_size: int, d_model: int, rng: np.random.Generator):
        self.params = {"table": rng.normal(0.0, 0.02, size=(vocab_size, d_model))}
        self.grads = {"table": np.zeros_like(self.params["table"])}
        self._idx = None

    def forward(self, idx: np.ndarray) -> np.ndarray:
        self._idx = idx
        return self.params["table"][idx]

    def backward(self, dout: np.ndarray) -> np.ndarray:
        self.grads["table"][...] = 0.0
        np.add.at(self.grads["table"], self._idx, dout)
        return None  # embedding ids have no upstream gradient

    def apply(self, idx: np.ndarray) -> np.ndarray:
        return self.params["table"][idx]


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def softmax_cross_entropy(logits: np.ndarray, targets: np.ndarray):
    """logits: (T, V), targets: (T,) int ids. Returns (loss, dlogits)."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=-1, keepdims=True)

    t = logits.shape[0]
    rows = np.arange(t)
    loss = -np.mean(np.log(probs[rows, targets] + EPS))

    dlogits = probs.copy()
    dlogits[rows, targets] -= 1.0
    dlogits /= t
    return loss, dlogits


class MLP:
    """Linear -> ReLU -> Linear feed-forward block."""

    def __init__(self, d_model: int, d_ff: int, rng: np.random.Generator):
        self.fc1 = Linear(d_model, d_ff, rng)
        self.fc2 = Linear(d_ff, d_model, rng)
        self.params = {}
        self.grads = {}
        self._pre_act = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = self.fc1.forward(x)
        self._pre_act = h
        a = relu(h)
        return self.fc2.forward(a)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        da = self.fc2.backward(dout)
        dh = da * (self._pre_act > 0.0)
        return self.fc1.backward(dh)

    def modules(self):
        return [self.fc1, self.fc2]

    def apply(self, x: np.ndarray) -> np.ndarray:
        return self.fc2.apply(relu(self.fc1.apply(x)))


class CausalSelfAttention:
    """Standard scaled dot-product multi-head self-attention, causally masked."""

    def __init__(self, d_model: int, n_heads: int, rng: np.random.Generator):
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.wq = Linear(d_model, d_model, rng)
        self.wk = Linear(d_model, d_model, rng)
        self.wv = Linear(d_model, d_model, rng)
        self.wo = Linear(d_model, d_model, rng)
        self.params = {}
        self.grads = {}
        self._cache = None

    def _split_heads(self, x: np.ndarray) -> np.ndarray:
        t = x.shape[0]
        return x.reshape(t, self.n_heads, self.d_head).transpose(1, 0, 2)

    def _merge_heads(self, x: np.ndarray) -> np.ndarray:
        t = x.shape[1]
        return x.transpose(1, 0, 2).reshape(t, self.d_model)

    def forward(self, x: np.ndarray) -> np.ndarray:
        t = x.shape[0]
        q = self._split_heads(self.wq.forward(x))
        k = self._split_heads(self.wk.forward(x))
        v = self._split_heads(self.wv.forward(x))

        scale = 1.0 / np.sqrt(self.d_head)
        raw_scores = q @ k.transpose(0, 2, 1)
        scores = raw_scores * scale

        mask = np.triu(np.ones((t, t), dtype=bool), k=1)
        scores = np.where(mask, -np.inf, scores)

        shifted = scores - scores.max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        attn = exp / exp.sum(axis=-1, keepdims=True)

        out_heads = attn @ v
        merged = self._merge_heads(out_heads)
        out = self.wo.forward(merged)

        self._cache = (q, k, v, attn, scale)
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        q, k, v, attn, scale = self._cache
        dmerged = self.wo.backward(dout)
        d_out_heads = self._split_heads(dmerged)

        dattn = d_out_heads @ v.transpose(0, 2, 1)
        dv = attn.transpose(0, 2, 1) @ d_out_heads

        s = (dattn * attn).sum(axis=-1, keepdims=True)
        dscores = attn * (dattn - s)
        draw_scores = dscores * scale

        dq = draw_scores @ k
        dk = draw_scores.transpose(0, 2, 1) @ q

        dx_q = self.wq.backward(self._merge_heads(dq))
        dx_k = self.wk.backward(self._merge_heads(dk))
        dx_v = self.wv.backward(self._merge_heads(dv))
        return dx_q + dx_k + dx_v

    def modules(self):
        return [self.wq, self.wk, self.wv, self.wo]

    def forward_step(self, x: np.ndarray, cache, layer_idx: int) -> np.ndarray:
        """Attend one new token against cached history; no backward support.

        ``x`` is shaped ``(1, d_model)``: the normalized input for the single
        new position. This token's key/value are written into ``cache`` at
        ``layer_idx`` before attending, so the result is identical to running
        ``forward`` on the whole prefix and taking its last row.
        """
        q = self._split_heads(self.wq.apply(x))
        k_new = self._split_heads(self.wk.apply(x))
        v_new = self._split_heads(self.wv.apply(x))

        k, v = cache.append_and_get(layer_idx, k_new, v_new)

        scale = 1.0 / np.sqrt(self.d_head)
        scores = (q @ k.transpose(0, 2, 1)) * scale
        shifted = scores - scores.max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        attn = exp / exp.sum(axis=-1, keepdims=True)

        out_heads = attn @ v
        merged = self._merge_heads(out_heads)
        return self.wo.apply(merged)


class TransformerBlock:
    """Pre-norm transformer block: x += Attn(LN(x)); x += MLP(LN(x))."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, rng: np.random.Generator):
        self.ln1 = LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, rng)
        self.ln2 = LayerNorm(d_model)
        self.mlp = MLP(d_model, d_ff, rng)
        self.params = {}
        self.grads = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = x + self.attn.forward(self.ln1.forward(x))
        x = x + self.mlp.forward(self.ln2.forward(x))
        return x

    def backward(self, dout: np.ndarray) -> np.ndarray:
        dmlp_in = self.mlp.backward(dout)
        dx2 = self.ln2.backward(dmlp_in)
        dout2 = dout + dx2

        dattn_in = self.attn.backward(dout2)
        dx1 = self.ln1.backward(dattn_in)
        return dout2 + dx1

    def modules(self):
        return [self.ln1, self.attn, self.ln2, self.mlp]

    def forward_step(self, x: np.ndarray, cache, layer_idx: int) -> np.ndarray:
        """Incremental counterpart to ``forward``, using ``cache`` for attention."""
        x = x + self.attn.forward_step(self.ln1.apply(x), cache, layer_idx)
        x = x + self.mlp.apply(self.ln2.apply(x))
        return x
