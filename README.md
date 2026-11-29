# draftrace

A terminal TUI where you step, keypress by keypress, through speculative
decoding on two tiny from-scratch numpy transformers: a fast draft model
proposing tokens and a larger target model verifying them. Accepted and
rejected tokens are color-coded live, with a from-scratch KV cache under
the hood and a benchmark mode reporting real tokens/sec speedup versus
vanilla decoding.

The project builds five things so far: a small causal char-transformer,
implemented and trained entirely with numpy (forward pass, manual backward
pass, and an Adam optimizer, all hand-written — no autodiff framework); a
from-scratch KV cache that lets either size of that model decode one token
at a time without recomputing attention over the whole prefix every step;
a speculative decoding loop that pairs a cheap `draft_config` model with a
larger `target_config` model, letting the draft model propose several
tokens ahead and the target model verify, accept, or reject them in one
pass, with running acceptance counts tracked for each decoder; a
step-through terminal UI that advances one verification round per
keypress, color-coding accepted, corrected, and bonus tokens live; and a
benchmark mode that runs both plain one-token-at-a-time decoding and
speculative decoding from the same prompt and the same trained weights,
timing each with real wall-clock measurements and reporting tokens/sec and
the resulting speedup.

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

# Equivalent, but one token at a time, reusing cached attention state:
cache = model.init_cache()
step_logits = np.stack([model.forward_step(int(t), cache) for t in token_ids[:8]])
```

Or run speculative decoding: a draft model proposes a few tokens ahead, a
target model verifies them in one pass, and mismatches fall back to the
target's own choice:

```python
from draftrace.model import CharTransformer, draft_config, target_config
from draftrace.provider import NumpyModelProvider
from draftrace.spec_decode import SpeculativeDecoder

vocab_size = tokenizer.vocab_size
draft = NumpyModelProvider(CharTransformer(draft_config(vocab_size), seed=0))
target = NumpyModelProvider(CharTransformer(target_config(vocab_size), seed=0))

decoder = SpeculativeDecoder(draft, target, k=4)
tokens, history = decoder.generate(token_ids[:8], max_new_tokens=12)
print(decoder.acceptance_rate)  # fraction of drafted tokens the target kept
```

Or step through speculative decoding interactively in a terminal: each
press of space or enter runs one propose-and-verify round, extending the
on-screen text with accepted tokens in green, the target's correction in
red when the draft was wrong, and a bonus token in yellow when every
proposal was accepted. Press `q` to quit.

```bash
python -m draftrace.tui
```

Or run benchmark mode: it decodes the same prompt to the same length twice
from the same trained weights, once with plain one-token-at-a-time decoding
and once with speculative decoding, timing both with real wall-clock
measurements and printing tokens/sec for each plus the resulting speedup:

```bash
python -m draftrace.benchmark
```

```
vanilla:      60 tokens in 0.0337s -> 1778.0 tok/s (60 target calls)
speculative:  60 tokens in 0.0346s -> 1735.3 tok/s (29 target calls, k=4, acceptance=0.29)
speedup: 0.98x
```

(Exact numbers vary by machine and run; on these tiny toy-sized models the
per-call python/numpy overhead can rival or exceed the compute saved by
skipping target-model calls, so the measured speedup is not always above
1x — see `## What this demonstrates` below for why that's still a faithful
benchmark result rather than a bug.)

Run the test suite:

```bash
python -m unittest discover -s tests
```

## Status

This project is built autonomously, milestone by milestone, and every
milestone is gated on its automated tests passing. Nothing here has been
hand-verified beyond what the test suite checks.

## What this demonstrates

- **Benchmark mode** — a report that runs plain one-token-at-a-time
  ("vanilla") decoding and speculative decoding from the same prompt and
  the same trained weights, times each with real wall-clock measurements,
  and prints tokens/sec for both plus the resulting speedup. Both
  strategies are timed calling only `ModelProvider.logits` on the target
  model, so the comparison isolates exactly what speculative decoding
  changes: vanilla pays one target-model call per generated token, while
  speculative decoding pays one call per *round* (up to `k` accepted
  tokens plus a bonus token per round), so fewer target-model calls are
  needed for the same output whenever the draft model's guesses are often
  right. See `vanilla_generate`, `speculative_generate`, and
  `run_benchmark` in [`draftrace/benchmark.py`](draftrace/benchmark.py),
  exercised with a deterministic fake provider in
  [`tests/test_benchmark.py`](tests/test_benchmark.py). Run it with
  `python -m draftrace.benchmark`.
- **Step-through terminal UI** — a keypress-driven loop that calls
  `SpeculativeDecoder.step` exactly once per keypress and renders the
  growing sequence with accepted, corrected, and bonus tokens tagged
  separately so a curses front end can color-code them live. The
  keypress-independent part — advancing one round, building the tagged
  token list, deciding when generation is finished — lives in
  `SteppingSession` in [`draftrace/tui.py`](draftrace/tui.py) and is
  exercised without a terminal in
  [`tests/test_tui.py`](tests/test_tui.py); `run`/`main` in the same file
  are the thin curses loop that reads a key and paints what
  `SteppingSession` reports. Run it with `python -m draftrace.tui`.
- **Inference optimisation (speculative decoding)** — a draft model
  proposes up to `k` tokens ahead, then a single target-model pass checks
  every proposal at once: a run of agreement is accepted for free, the
  first disagreement falls back to the target's own token, and full
  agreement earns one bonus token from the same verification pass.
  Running accept/reject counts are tracked per decoder. See
  `SpeculativeDecoder.step` and `.generate` in
  [`draftrace/spec_decode.py`](draftrace/spec_decode.py), exercised against
  both matching and disagreeing models in
  [`tests/test_spec_decode.py`](tests/test_spec_decode.py). The draft and
  target sizes it pairs come from `draft_config` and `target_config` in
  [`draftrace/model.py`](draftrace/model.py).
- **Inference optimisation (KV cache)** — a from-scratch key/value cache
  that lets `CharTransformer` decode a sequence one new token at a time,
  attending each new token only against cached history instead of
  recomputing attention over the whole prefix from scratch. The same cache
  class and `forward_step` method serve both the draft and target model
  sizes. See [`draftrace/kv_cache.py`](draftrace/kv_cache.py)
  (`KVCache.append_and_get`), `CausalSelfAttention.forward_step` and
  `TransformerBlock.forward_step` in [`draftrace/nn.py`](draftrace/nn.py),
  and `CharTransformer.forward_step`/`init_cache` in
  [`draftrace/model.py`](draftrace/model.py). Correctness — that
  incremental decoding produces exactly the same logits as a full forward
  pass — is checked in
  [`tests/test_model.py`](tests/test_model.py)`::TestKVCacheDecoding` and
  the cache's own bookkeeping in
  [`tests/test_kv_cache.py`](tests/test_kv_cache.py).
- **Model abstraction behind a provider interface** — all model
  consumers, including `SpeculativeDecoder`, depend on `ModelProvider`,
  never on the numpy transformer directly, so the decoding loop can't care
  whether it's talking to a trained model or a test double. See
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

Quantization and batching are not implemented in this project.
