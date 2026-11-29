"""Train the tiny draft and target models on the toy corpus and report loss.

Run with: python -m draftrace.demo
"""
from __future__ import annotations

import numpy as np

from draftrace.corpus import TOY_CORPUS
from draftrace.model import CharTransformer, draft_config, target_config
from draftrace.tokenizer import CharTokenizer
from draftrace.train import train_model

SEED = 1234
SEQ_LEN = 32
STEPS = 200


def main() -> None:
    tokenizer = CharTokenizer(TOY_CORPUS)
    token_ids = np.array(tokenizer.encode(TOY_CORPUS))

    for name, config_fn in (("draft", draft_config), ("target", target_config)):
        config = config_fn(tokenizer.vocab_size, max_seq_len=SEQ_LEN + 1)
        model = CharTransformer(config, seed=SEED)
        losses = train_model(model, token_ids, seed=SEED, steps=STEPS, seq_len=SEQ_LEN)
        print(
            f"{name:>6} model: d_model={config.d_model:>3} n_layers={config.n_layers} "
            f"first_loss={losses[0]:.4f} last_loss={losses[-1]:.4f}"
        )


if __name__ == "__main__":
    main()
