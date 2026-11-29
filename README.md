# draftrace

A terminal TUI where you step, keypress by keypress, through speculative
decoding on two tiny from-scratch numpy transformers: a fast draft model
proposing tokens and a larger target model verifying them. Accepted and
rejected tokens are color-coded live, with a from-scratch KV cache under
the hood and a benchmark mode reporting real tokens/sec speedup versus
vanilla decoding.

This milestone builds the two models themselves: a small causal
char-transformer, implemented and trained entirely with numpy (forward
pass, manual backward pass, and an Adam optimizer, all hand-written — no
autodiff framework). A `draft_config` preset and a larger `target_config`
preset share the same architecture at different sizes, which is what
speculative decoding (a later milestone) needs: a cheap model to propose
tokens and an expensive one to verify them.

## Install

```bash
pip install numpy
```

Or, to install the package itself (editable, for running `python -m draftrace.demo` from anywhere):

```bash
pip install -e .
```

`numpy` is the only runtime dependency. Writing a correct, reasonably
fast matrix/tensor library by hand instead of using numpy would be
unreasonable for a project about transformer internals rather than about
array kernels; everything built on top of it — the transformer layers,
backward passes, tokenizer, and optimizer — is original code in this
repository.

## Usage

Train the tiny draft and target models on a built-in toy corpus and print
their loss curves:

```bash
python -m draftrace.demo
```

Or drive it from Python directly:

```python
import numpy as np
from draftrace.model import CharTransformer, draft_config
from draftrace.tokenizer import CharTokenizer
from draftrace.train import train_model

text = "the quick brown fox jumps over the lazy dog"
tokenizer = CharTokenizer(text)
token_ids = np.array(tokenizer.encode(text))

config = draft_config(tokenizer.vocab_size, max_seq_len=16)
model = CharTransformer(config, seed=0)
losses = train_model(model, token_ids, seed=0, steps=100, seq_len=15)

logits = model.forward(token_ids[:8])  # (8, vocab_size)
```

Run the test suite:

```bash
python -m unittest discover -s tests
```

## Status

This project is built autonomously, milestone by milestone, and every
milestone is gated on its automated tests passing. Nothing here has been
hand-verified beyond what the test suite checks.

## What this demonstrates

- **Inference optimisation (speculative decoding, foundation)** — two
  model sizes sharing one architecture, so a later milestone can run a
  cheap draft model ahead of an expensive target model and verify its
  guesses. See `draft_config` and `target_config` in
  [`draftrace/model.py`](draftrace/model.py).
- **Model abstraction behind a provider interface** — all model
  consumers depend on `ModelProvider`, never on the numpy transformer
  directly, so the eventual speculative-decoding loop can't care whether
  it's talking to a trained model or a test double. See
  [`draftrace/provider.py`](draftrace/provider.py) (`ModelProvider`,
  `NumpyModelProvider`, and the deterministic `FakeModelProvider` used in
  tests).
- **From-scratch numpy transformer** — causal multi-head self-attention,
  layer norm, and a feed-forward block, each with a hand-derived backward
  pass (no autodiff), verified against finite-difference gradients in
  [`tests/test_nn_gradcheck.py`](tests/test_nn_gradcheck.py). See
  [`draftrace/nn.py`](draftrace/nn.py).
- **Deterministic seeded training** — a single seed controls both weight
  initialization and the order training windows are sampled, so training
  is fully reproducible. See [`draftrace/train.py`](draftrace/train.py)
  and `tests/test_train.py::test_same_seed_is_fully_deterministic`.

Quantization, the KV cache, batching, and the full speculative decoding
loop are later milestones and are not implemented yet.
