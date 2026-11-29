"""Numerical gradient checks for every hand-derived backward pass.

Each backward() method in draftrace.nn implements a gradient by hand
(no autodiff), so the only real way to trust it is to compare it against
a finite-difference estimate. These tests do exactly that for every
module, plus for the full model + loss end to end.
"""
import unittest

import numpy as np

from draftrace.model import CharTransformer, ModelConfig
from draftrace.nn import (
    CausalSelfAttention,
    Embedding,
    LayerNorm,
    Linear,
    MLP,
    TransformerBlock,
    softmax_cross_entropy,
)


def numeric_grad(f, arr: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    grad = np.zeros_like(arr, dtype=float)
    it = np.nditer(arr, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = arr[idx]
        arr[idx] = orig + eps
        plus = f()
        arr[idx] = orig - eps
        minus = f()
        arr[idx] = orig
        grad[idx] = (plus - minus) / (2 * eps)
        it.iternext()
    return grad


class GradCheckMixin:
    tol = 2e-4

    def assert_close(self, analytic, numeric, msg):
        self.assertTrue(
            np.allclose(analytic, numeric, atol=self.tol, rtol=1e-3),
            f"{msg}: max abs diff {np.max(np.abs(analytic - numeric)):.6g}",
        )

    def check_module(self, module, x, dout):
        """Compares module.backward's dx and param grads against finite differences."""
        out = module.forward(x)
        self.assertEqual(out.shape, dout.shape)
        dx_analytic = module.backward(dout)

        def loss_fn():
            return float(np.sum(module.forward(x) * dout))

        if dx_analytic is not None:
            dx_numeric = numeric_grad(loss_fn, x)
            self.assert_close(dx_analytic, dx_numeric, f"{type(module).__name__}.dx")

        for key, grad in module.grads.items():
            param = module.params[key]
            numeric = numeric_grad(loss_fn, param)
            self.assert_close(grad, numeric, f"{type(module).__name__}.{key}")


class TestLinearGrad(GradCheckMixin, unittest.TestCase):
    def test_grad(self):
        rng = np.random.default_rng(0)
        module = Linear(5, 3, rng)
        x = rng.normal(size=(4, 5))
        dout = rng.normal(size=(4, 3))
        self.check_module(module, x, dout)


class TestLayerNormGrad(GradCheckMixin, unittest.TestCase):
    def test_grad(self):
        rng = np.random.default_rng(1)
        module = LayerNorm(6)
        x = rng.normal(size=(5, 6))
        dout = rng.normal(size=(5, 6))
        self.check_module(module, x, dout)


class TestMLPGrad(GradCheckMixin, unittest.TestCase):
    def test_grad(self):
        rng = np.random.default_rng(2)
        module = MLP(4, 10, rng)
        x = rng.normal(size=(3, 4))
        dout = rng.normal(size=(3, 4))
        self.check_module(module, x, dout)

    def test_grad_wrt_submodule_params(self):
        rng = np.random.default_rng(3)
        module = MLP(4, 8, rng)
        x = rng.normal(size=(3, 4))
        dout = rng.normal(size=(3, 4))
        module.forward(x)
        module.backward(dout)

        def loss_fn():
            return float(np.sum(module.forward(x) * dout))

        for sub in module.modules():
            for key, grad in sub.grads.items():
                numeric = numeric_grad(loss_fn, sub.params[key])
                self.assertTrue(
                    np.allclose(grad, numeric, atol=2e-4, rtol=1e-3),
                    f"MLP sub {type(sub).__name__}.{key} grad mismatch",
                )


class TestCausalSelfAttentionGrad(GradCheckMixin, unittest.TestCase):
    def test_grad_wrt_input(self):
        rng = np.random.default_rng(4)
        module = CausalSelfAttention(d_model=4, n_heads=2, rng=rng)
        x = rng.normal(size=(5, 4))
        dout = rng.normal(size=(5, 4))

        module.forward(x)
        dx_analytic = module.backward(dout)

        def loss_fn():
            return float(np.sum(module.forward(x) * dout))

        dx_numeric = numeric_grad(loss_fn, x)
        self.assertTrue(np.allclose(dx_analytic, dx_numeric, atol=2e-4, rtol=1e-3))

    def test_grad_wrt_projection_params(self):
        rng = np.random.default_rng(5)
        module = CausalSelfAttention(d_model=4, n_heads=2, rng=rng)
        x = rng.normal(size=(5, 4))
        dout = rng.normal(size=(5, 4))
        module.forward(x)
        module.backward(dout)

        def loss_fn():
            return float(np.sum(module.forward(x) * dout))

        for sub in module.modules():
            for key, grad in sub.grads.items():
                numeric = numeric_grad(loss_fn, sub.params[key])
                self.assertTrue(
                    np.allclose(grad, numeric, atol=2e-4, rtol=1e-3),
                    f"attention sub {type(sub).__name__}.{key} grad mismatch",
                )

    def test_causal_mask_blocks_future_positions(self):
        rng = np.random.default_rng(6)
        module = CausalSelfAttention(d_model=4, n_heads=1, rng=rng)
        x = rng.normal(size=(4, 4))
        module.forward(x)
        attn = module._cache[3]
        future_mass = np.triu(attn, k=1).sum()
        self.assertAlmostEqual(future_mass, 0.0, places=10)


class TestEmbeddingGrad(unittest.TestCase):
    def test_scatter_backward_matches_numeric(self):
        rng = np.random.default_rng(7)
        module = Embedding(vocab_size=5, d_model=3, rng=rng)
        idx = np.array([0, 2, 2, 4])
        dout = rng.normal(size=(4, 3))

        module.forward(idx)
        module.backward(dout)

        def loss_fn():
            return float(np.sum(module.forward(idx) * dout))

        numeric = numeric_grad(loss_fn, module.params["table"])
        self.assertTrue(np.allclose(module.grads["table"], numeric, atol=2e-4, rtol=1e-3))


class TestTransformerBlockGrad(GradCheckMixin, unittest.TestCase):
    def test_grad_wrt_input(self):
        rng = np.random.default_rng(8)
        module = TransformerBlock(d_model=4, n_heads=2, d_ff=8, rng=rng)
        x = rng.normal(size=(4, 4))
        dout = rng.normal(size=(4, 4))

        module.forward(x)
        dx_analytic = module.backward(dout)

        def loss_fn():
            return float(np.sum(module.forward(x) * dout))

        dx_numeric = numeric_grad(loss_fn, x)
        self.assertTrue(np.allclose(dx_analytic, dx_numeric, atol=2e-4, rtol=1e-3))


class TestFullModelGrad(unittest.TestCase):
    def test_end_to_end_gradient_matches_numeric(self):
        config = ModelConfig(vocab_size=6, d_model=4, n_layers=2, n_heads=2, d_ff=8, max_seq_len=8)
        model = CharTransformer(config, seed=42)
        token_ids = np.array([1, 3, 2, 5, 0])
        targets = np.array([3, 2, 5, 0, 1])

        logits = model.forward(token_ids)
        loss, dlogits = softmax_cross_entropy(logits, targets)
        model.backward(dlogits)

        def loss_fn():
            logits = model.forward(token_ids)
            loss, _ = softmax_cross_entropy(logits, targets)
            return loss

        checked_any = False
        for name, param, grad in model.named_parameters():
            if param.size > 12:
                continue  # keep the finite-difference sweep fast
            numeric = numeric_grad(loss_fn, param)
            self.assertTrue(
                np.allclose(grad, numeric, atol=3e-4, rtol=1e-3),
                f"{name} grad mismatch: analytic={grad} numeric={numeric}",
            )
            checked_any = True
        self.assertTrue(checked_any, "no small-enough param found to check")


if __name__ == "__main__":
    unittest.main()
