"""Speculative decoding loop: a draft model proposes, a target model verifies.

The idea this file implements: instead of calling the expensive target model
once per output token, call the cheap draft model ``k`` times to *propose* a
run of ``k`` tokens, then call the target model once to check all ``k``
proposals in a single forward pass. Any proposed token that matches what the
target would have produced on its own is accepted "for free" (the draft
model did the work, the target model only had to confirm it); the moment a
proposal disagrees with the target, decoding falls back to the target's own
token and the remaining proposals in that batch are discarded. If every
proposal is accepted, the already-computed verification pass hands back one
extra "bonus" token at no additional cost.

This module only depends on ``ModelProvider.logits``, never on
``CharTransformer`` directly, so it can be driven by ``FakeModelProvider`` in
tests and by real trained models (``NumpyModelProvider``) identically. Both
providers must share a vocabulary -- draft and target disagreeing about what
a token id means would make "does the target agree with the draft" nonsense.

Acceptance is decided greedily: a proposed token is accepted exactly when it
equals the target model's own argmax prediction at that position. This keeps
the loop fully deterministic (no sampling, no randomness to seed) while
still exercising the real accept/reject control flow speculative decoding is
built on.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from draftrace.provider import ModelProvider


@dataclass(frozen=True)
class StepResult:
    """Outcome of proposing and verifying one batch of up to ``k`` tokens.

    ``proposed`` is everything the draft model guessed, in order.
    ``accepted`` is the leading run of those guesses the target model agreed
    with. ``correction`` is the target's own token at the first point of
    disagreement (``None`` if every proposal was accepted). ``bonus`` is an
    extra token the target hands over for free when every proposal was
    accepted (``None`` otherwise), since verifying the full proposed run
    already computed the logits needed to predict one token past it.
    """

    proposed: Tuple[int, ...]
    accepted: Tuple[int, ...]
    correction: Optional[int]
    bonus: Optional[int]

    @property
    def new_tokens(self) -> Tuple[int, ...]:
        """Tokens that should actually be appended to the running sequence."""
        tail: Tuple[int, ...] = ()
        if self.correction is not None:
            tail = (self.correction,)
        elif self.bonus is not None:
            tail = (self.bonus,)
        return self.accepted + tail

    @property
    def all_accepted(self) -> bool:
        return len(self.accepted) == len(self.proposed)


class SpeculativeDecoder:
    """Drives a draft provider and a target provider through one spec-decode loop.

    Tracks how many tokens were proposed versus accepted across every call to
    ``step``, so callers (a benchmark, a TUI) can report a running acceptance
    rate without recomputing it from history.
    """

    def __init__(self, draft: ModelProvider, target: ModelProvider, k: int):
        if draft.vocab_size != target.vocab_size:
            raise ValueError(
                "draft and target providers must share a vocabulary: "
                f"{draft.vocab_size} != {target.vocab_size}"
            )
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")

        self.draft = draft
        self.target = target
        self.k = k
        self.num_proposed = 0
        self.num_accepted = 0

    @property
    def acceptance_rate(self) -> float:
        """Fraction of proposed tokens accepted so far, 0.0 if none proposed yet."""
        if self.num_proposed == 0:
            return 0.0
        return self.num_accepted / self.num_proposed

    def step(self, token_ids: np.ndarray) -> StepResult:
        """Propose up to ``k`` tokens after ``token_ids`` and verify them.

        ``token_ids`` is the sequence generated so far (prompt plus any
        previously accepted tokens); it is not mutated. Returns a
        ``StepResult`` describing what was proposed, accepted, and whether a
        correction or bonus token resulted.
        """
        token_ids = np.asarray(token_ids, dtype=int)
        context_len = token_ids.shape[0]

        draft_seq = token_ids
        proposed: List[int] = []
        for _ in range(self.k):
            draft_logits = self.draft.logits(draft_seq)
            next_token = int(np.argmax(draft_logits[-1]))
            proposed.append(next_token)
            draft_seq = np.concatenate([draft_seq, [next_token]])

        verify_seq = np.concatenate([token_ids, proposed])
        target_logits = self.target.logits(verify_seq)
        # target_logits[context_len - 1] predicts the token right after the
        # original context, i.e. proposed[0]; row context_len - 1 + i then
        # predicts proposed[i].
        first_pred_row = context_len - 1

        accepted: List[int] = []
        correction: Optional[int] = None
        for i, drafted in enumerate(proposed):
            target_pick = int(np.argmax(target_logits[first_pred_row + i]))
            if target_pick == drafted:
                accepted.append(drafted)
            else:
                correction = target_pick
                break

        bonus: Optional[int] = None
        if correction is None:
            bonus = int(np.argmax(target_logits[first_pred_row + len(proposed)]))

        self.num_proposed += len(proposed)
        self.num_accepted += len(accepted)

        return StepResult(
            proposed=tuple(proposed),
            accepted=tuple(accepted),
            correction=correction,
            bonus=bonus,
        )

    def generate(self, prompt_ids: np.ndarray, max_new_tokens: int) -> Tuple[np.ndarray, List[StepResult]]:
        """Repeatedly call ``step`` until at least ``max_new_tokens`` new tokens
        have been appended to ``prompt_ids``.

        Returns the full token sequence (prompt plus generated tokens,
        trimmed to exactly ``max_new_tokens`` new ones) and the list of
        per-step results, so a caller can inspect accept/reject history.
        """
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, got {max_new_tokens}")

        tokens = np.asarray(prompt_ids, dtype=int).copy()
        prompt_len = tokens.shape[0]
        history: List[StepResult] = []

        while tokens.shape[0] - prompt_len < max_new_tokens:
            result = self.step(tokens)
            history.append(result)
            tokens = np.concatenate([tokens, result.new_tokens])

        tokens = tokens[: prompt_len + max_new_tokens]
        return tokens, history
