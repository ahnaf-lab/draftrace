"""A small from-scratch Adam optimizer operating on named numpy arrays."""
from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np


class Adam:
    def __init__(self, lr: float = 1e-2, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self._m = {}
        self._v = {}

    def step(self, named_params: Iterable[Tuple[str, np.ndarray, np.ndarray]]) -> None:
        self.t += 1
        for name, param, grad in named_params:
            if name not in self._m:
                self._m[name] = np.zeros_like(param)
                self._v[name] = np.zeros_like(param)
            m, v = self._m[name], self._v[name]
            m[...] = self.beta1 * m + (1 - self.beta1) * grad
            v[...] = self.beta2 * v + (1 - self.beta2) * (grad ** 2)
            m_hat = m / (1 - self.beta1 ** self.t)
            v_hat = v / (1 - self.beta2 ** self.t)
            param[...] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
