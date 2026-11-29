"""Step-through terminal UI for speculative decoding.

The milestone this file implements: a user presses a key to advance exactly
one verification round of ``SpeculativeDecoder``, and the growing output is
rendered with accepted tokens, the target's correction, and bonus tokens
each colored differently, live.

The logic is split in two so it can be tested without a real terminal:
``SteppingSession`` drives the decoder one round at a time and exposes the
token-by-token render state as plain data (no curses). ``run`` is the thin
curses loop that reads a keypress and paints whatever ``SteppingSession``
currently reports; it has no decoding logic of its own and is intentionally
not unit tested, matching how curses screens are conventionally tested
(manually, via ``python -m draftrace.tui``) rather than with assertions.
"""
from __future__ import annotations

import curses
from dataclasses import dataclass
from typing import List

import numpy as np

from draftrace.corpus import TOY_CORPUS
from draftrace.model import CharTransformer, draft_config, target_config
from draftrace.provider import NumpyModelProvider
from draftrace.spec_decode import SpeculativeDecoder, StepResult
from draftrace.tokenizer import CharTokenizer
from draftrace.train import train_model

SEED = 1234
TRAIN_SEQ_LEN = 32
TRAIN_STEPS = 200
PROMPT = "the quick "
MAX_NEW_TOKENS = 40
K = 4

# Status labels used both to tag rendered tokens and to look up curses color
# pairs; kept as plain strings (not an enum) so tests can compare against
# literals without importing curses.
STATUS_PROMPT = "prompt"
STATUS_ACCEPTED = "accepted"
STATUS_CORRECTED = "corrected"
STATUS_BONUS = "bonus"


@dataclass(frozen=True)
class RenderToken:
    """One character of the running sequence, tagged with why it's there."""

    token_id: int
    text: str
    status: str


class SteppingSession:
    """Drives a ``SpeculativeDecoder`` one verification round per keypress.

    Holds the full token sequence generated so far plus the history of
    ``StepResult``s, and can rebuild the sequence as a list of
    ``RenderToken`` for display -- prompt tokens, accepted tokens, the
    target's correction, and bonus tokens are each tagged separately.
    """

    def __init__(
        self,
        decoder: SpeculativeDecoder,
        tokenizer: CharTokenizer,
        prompt_ids: np.ndarray,
        max_new_tokens: int,
    ):
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, got {max_new_tokens}")

        self.decoder = decoder
        self.tokenizer = tokenizer
        self.tokens = np.asarray(prompt_ids, dtype=int).copy()
        self.prompt_len = self.tokens.shape[0]
        self.max_new_tokens = max_new_tokens
        self.history: List[StepResult] = []

    @property
    def rounds_done(self) -> int:
        return len(self.history)

    @property
    def is_finished(self) -> bool:
        return self.tokens.shape[0] - self.prompt_len >= self.max_new_tokens

    def advance(self) -> StepResult:
        """Run exactly one propose-then-verify round and extend the sequence."""
        if self.is_finished:
            raise RuntimeError("session already finished; no more rounds to advance")

        result = self.decoder.step(self.tokens)
        self.tokens = np.concatenate([self.tokens, result.new_tokens])
        self.history.append(result)
        return result

    def rendered_tokens(self) -> List[RenderToken]:
        """The full sequence so far, one entry per character, with a status."""
        out: List[RenderToken] = []
        for raw_id in self.tokens[: self.prompt_len]:
            token_id = int(raw_id)
            out.append(RenderToken(token_id, self.tokenizer.decode([token_id]), STATUS_PROMPT))

        for result in self.history:
            for raw_id in result.accepted:
                token_id = int(raw_id)
                out.append(
                    RenderToken(token_id, self.tokenizer.decode([token_id]), STATUS_ACCEPTED)
                )
            if result.correction is not None:
                token_id = int(result.correction)
                out.append(
                    RenderToken(token_id, self.tokenizer.decode([token_id]), STATUS_CORRECTED)
                )
            elif result.bonus is not None:
                token_id = int(result.bonus)
                out.append(
                    RenderToken(token_id, self.tokenizer.decode([token_id]), STATUS_BONUS)
                )

        return out


def _build_session() -> SteppingSession:
    tokenizer = CharTokenizer(TOY_CORPUS)
    token_ids = np.array(tokenizer.encode(TOY_CORPUS))
    vocab_size = tokenizer.vocab_size

    draft_model = CharTransformer(draft_config(vocab_size, max_seq_len=128), seed=SEED)
    target_model = CharTransformer(target_config(vocab_size, max_seq_len=128), seed=SEED)
    train_model(draft_model, token_ids, seed=SEED, steps=TRAIN_STEPS, seq_len=TRAIN_SEQ_LEN)
    train_model(target_model, token_ids, seed=SEED, steps=TRAIN_STEPS, seq_len=TRAIN_SEQ_LEN)

    draft = NumpyModelProvider(draft_model)
    target = NumpyModelProvider(target_model)
    decoder = SpeculativeDecoder(draft, target, k=K)

    prompt_ids = np.array(tokenizer.encode(PROMPT))
    return SteppingSession(decoder, tokenizer, prompt_ids, max_new_tokens=MAX_NEW_TOKENS)


_STATUS_COLOR_PAIR = {
    STATUS_PROMPT: 1,
    STATUS_ACCEPTED: 2,
    STATUS_CORRECTED: 3,
    STATUS_BONUS: 4,
}


def run(stdscr, session: SteppingSession) -> None:
    """Curses main loop: redraw on every keypress, step on space/enter."""
    curses.curs_set(0)
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(1, curses.COLOR_WHITE, -1)
    curses.init_pair(2, curses.COLOR_GREEN, -1)
    curses.init_pair(3, curses.COLOR_RED, -1)
    curses.init_pair(4, curses.COLOR_YELLOW, -1)

    while True:
        stdscr.erase()
        height, width = stdscr.getmaxyx()
        row, col = 0, 0
        for rt in session.rendered_tokens():
            if col >= width - 1:
                row += 1
                col = 0
            if row >= height - 4:
                break
            stdscr.addstr(row, col, rt.text, curses.color_pair(_STATUS_COLOR_PAIR[rt.status]))
            col += len(rt.text)

        stats_row = min(row + 2, height - 2)
        decoder = session.decoder
        stdscr.addstr(
            stats_row,
            0,
            f"round {session.rounds_done}  "
            f"accepted/proposed {decoder.num_accepted}/{decoder.num_proposed}  "
            f"acceptance rate {decoder.acceptance_rate:.2f}",
        )

        help_row = min(stats_row + 1, height - 1)
        if session.is_finished:
            stdscr.addstr(help_row, 0, "done -- press q to quit")
        else:
            stdscr.addstr(help_row, 0, "space/enter: step one round   q: quit")

        stdscr.refresh()

        key = stdscr.getch()
        if key in (ord("q"), ord("Q")):
            return
        if key in (ord(" "), curses.KEY_ENTER, 10, 13) and not session.is_finished:
            session.advance()


def main() -> None:
    session = _build_session()
    curses.wrapper(run, session)


if __name__ == "__main__":
    main()
