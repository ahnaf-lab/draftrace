"""Character-level tokenizer with a deterministic, sorted vocabulary."""
from __future__ import annotations

from typing import List, Sequence


class CharTokenizer:
    """Maps characters to integer ids and back.

    The vocabulary is the sorted set of unique characters seen in the
    training corpus, so building it twice from the same text always
    produces the same id assignment.
    """

    def __init__(self, text: str):
        if not text:
            raise ValueError("cannot build a tokenizer from empty text")
        chars = sorted(set(text))
        self.itos: List[str] = chars
        self.stoi = {ch: i for i, ch in enumerate(chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> List[int]:
        try:
            return [self.stoi[ch] for ch in text]
        except KeyError as exc:
            raise ValueError(f"character {exc.args[0]!r} is not in the vocabulary") from exc

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.itos[i] for i in ids)
