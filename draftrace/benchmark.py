"""Benchmark mode: measure the real tokens/sec speedup speculative decoding
gives over vanilla (one-token-at-a-time) decoding.

Both decoding strategies call ``ModelProvider.logits`` on the target model
and nothing else is timed, so the comparison isolates exactly what
speculative decoding changes: how many target-model forward passes are
needed to produce a given number of tokens. Vanilla decoding calls the
target once per generated token. Speculative decoding (``SpeculativeDecoder``
from ``draftrace.spec_decode``) calls it once per *round*, where a round can
yield up to ``k`` accepted tokens plus a bonus token, so fewer rounds are
needed for the same output length whenever the draft model's guesses are
often right.

The wall-clock timings here are real measurements (``time.perf_counter``),
not simulated, so repeated runs will not report identical seconds. What is
seeded and fully reproducible is everything that determines *how much work*
each strategy does: the trained model weights, the prompt, and therefore the
token sequences produced and the number of target-model calls each strategy
needs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from draftrace.provider import ModelProvider
from draftrace.spec_decode import SpeculativeDecoder


@dataclass(frozen=True)
class DecodeStats:
    """Measured cost of producing ``num_tokens`` new tokens."""

    num_tokens: int
    target_calls: int
    elapsed_seconds: float

    @property
    def tokens_per_second(self) -> float:
        if self.elapsed_seconds <= 0:
            return float("inf")
        return self.num_tokens / self.elapsed_seconds


@dataclass(frozen=True)
class BenchmarkReport:
    """Side-by-side cost of vanilla versus speculative decoding."""

    vanilla: DecodeStats
    speculative: DecodeStats
    acceptance_rate: float
    k: int

    @property
    def speedup(self) -> float:
        """How many times faster speculative decoding ran, in tokens/sec."""
        if self.vanilla.tokens_per_second <= 0:
            return 0.0
        return self.speculative.tokens_per_second / self.vanilla.tokens_per_second


def vanilla_generate(
    target: ModelProvider, prompt_ids: np.ndarray, max_new_tokens: int
) -> tuple[np.ndarray, DecodeStats]:
    """Greedy-decode one token at a time using only the target model.

    This is the baseline speculative decoding is compared against: no draft
    model, no batched proposals -- every new token costs one target-model
    call over the sequence generated so far.
    """
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be at least 1, got {max_new_tokens}")

    tokens = np.asarray(prompt_ids, dtype=int).copy()
    start = time.perf_counter()
    for _ in range(max_new_tokens):
        logits = target.logits(tokens)
        next_token = int(np.argmax(logits[-1]))
        tokens = np.concatenate([tokens, [next_token]])
    elapsed = time.perf_counter() - start

    stats = DecodeStats(num_tokens=max_new_tokens, target_calls=max_new_tokens, elapsed_seconds=elapsed)
    return tokens, stats


def speculative_generate(
    decoder: SpeculativeDecoder, prompt_ids: np.ndarray, max_new_tokens: int
) -> tuple[np.ndarray, DecodeStats]:
    """Decode ``max_new_tokens`` tokens with ``decoder``, timing the whole run.

    ``decoder`` calls the target model exactly once per round regardless of
    how many of its ``k`` proposals are accepted, so the number of rounds
    run (``len(history)``) is exactly the number of target-model calls paid
    for.
    """
    start = time.perf_counter()
    tokens, history = decoder.generate(prompt_ids, max_new_tokens)
    elapsed = time.perf_counter() - start

    stats = DecodeStats(num_tokens=max_new_tokens, target_calls=len(history), elapsed_seconds=elapsed)
    return tokens, stats


def run_benchmark(
    draft: ModelProvider,
    target: ModelProvider,
    prompt_ids: np.ndarray,
    max_new_tokens: int,
    k: int,
) -> BenchmarkReport:
    """Run both decoding strategies from the same prompt and report their cost."""
    decoder = SpeculativeDecoder(draft, target, k=k)

    _, vanilla_stats = vanilla_generate(target, prompt_ids, max_new_tokens)
    _, speculative_stats = speculative_generate(decoder, prompt_ids, max_new_tokens)

    return BenchmarkReport(
        vanilla=vanilla_stats,
        speculative=speculative_stats,
        acceptance_rate=decoder.acceptance_rate,
        k=k,
    )


def format_report(report: BenchmarkReport) -> str:
    """Render a ``BenchmarkReport`` as the human-readable lines ``main`` prints."""
    lines = [
        f"vanilla:      {report.vanilla.num_tokens} tokens in "
        f"{report.vanilla.elapsed_seconds:.4f}s -> {report.vanilla.tokens_per_second:.1f} tok/s "
        f"({report.vanilla.target_calls} target calls)",
        f"speculative:  {report.speculative.num_tokens} tokens in "
        f"{report.speculative.elapsed_seconds:.4f}s -> {report.speculative.tokens_per_second:.1f} tok/s "
        f"({report.speculative.target_calls} target calls, k={report.k}, "
        f"acceptance={report.acceptance_rate:.2f})",
        f"speedup: {report.speedup:.2f}x",
    ]
    return "\n".join(lines)


def main() -> None:
    import numpy as np

    from draftrace.corpus import TOY_CORPUS
    from draftrace.model import CharTransformer, draft_config, target_config
    from draftrace.provider import NumpyModelProvider
    from draftrace.tokenizer import CharTokenizer
    from draftrace.train import train_model

    seed = 1234
    seq_len = 32
    steps = 200
    prompt = "the quick "
    max_new_tokens = 60
    k = 4

    tokenizer = CharTokenizer(TOY_CORPUS)
    token_ids = np.array(tokenizer.encode(TOY_CORPUS))
    vocab_size = tokenizer.vocab_size

    draft_model = CharTransformer(draft_config(vocab_size, max_seq_len=128), seed=seed)
    target_model = CharTransformer(target_config(vocab_size, max_seq_len=128), seed=seed)
    train_model(draft_model, token_ids, seed=seed, steps=steps, seq_len=seq_len)
    train_model(target_model, token_ids, seed=seed, steps=steps, seq_len=seq_len)

    draft = NumpyModelProvider(draft_model)
    target = NumpyModelProvider(target_model)
    prompt_ids = np.array(tokenizer.encode(prompt))

    report = run_benchmark(draft, target, prompt_ids, max_new_tokens=max_new_tokens, k=k)
    print(format_report(report))


if __name__ == "__main__":
    main()
