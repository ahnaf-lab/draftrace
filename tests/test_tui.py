import unittest

import numpy as np

from draftrace.provider import FakeModelProvider
from draftrace.spec_decode import SpeculativeDecoder
from draftrace.tokenizer import CharTokenizer
from draftrace.tui import (
    STATUS_ACCEPTED,
    STATUS_BONUS,
    STATUS_CORRECTED,
    STATUS_PROMPT,
    SteppingSession,
)


def make_session(target_seed: int, max_new_tokens: int = 6, k: int = 4) -> SteppingSession:
    tokenizer = CharTokenizer("abcdefgh")
    draft = FakeModelProvider(vocab_size=8, seed=0)
    target = FakeModelProvider(vocab_size=8, seed=target_seed)
    decoder = SpeculativeDecoder(draft, target, k=k)
    prompt_ids = np.array(tokenizer.encode("bcd"))
    return SteppingSession(decoder, tokenizer, prompt_ids, max_new_tokens=max_new_tokens)


class TestSteppingSessionInitialState(unittest.TestCase):
    def test_rejects_non_positive_max_new_tokens(self):
        tokenizer = CharTokenizer("abcdefgh")
        decoder = SpeculativeDecoder(
            FakeModelProvider(vocab_size=8), FakeModelProvider(vocab_size=8), k=2
        )
        with self.assertRaises(ValueError):
            SteppingSession(decoder, tokenizer, np.array([0]), max_new_tokens=0)

    def test_starts_with_only_prompt_tokens_rendered(self):
        session = make_session(target_seed=0)
        rendered = session.rendered_tokens()

        self.assertEqual(len(rendered), 3)
        self.assertEqual("".join(rt.text for rt in rendered), "bcd")
        self.assertTrue(all(rt.status == STATUS_PROMPT for rt in rendered))

    def test_not_finished_before_any_round(self):
        session = make_session(target_seed=0)
        self.assertFalse(session.is_finished)
        self.assertEqual(session.rounds_done, 0)


class TestSteppingSessionAdvanceFullAcceptance(unittest.TestCase):
    def test_advance_tags_accepted_run_and_bonus(self):
        session = make_session(target_seed=0, max_new_tokens=6)

        result = session.advance()

        self.assertEqual(session.rounds_done, 1)
        self.assertTrue(result.all_accepted)
        self.assertIsNotNone(result.bonus)

        rendered = session.rendered_tokens()
        self.assertEqual(len(rendered), 3 + len(result.accepted) + 1)
        tail_statuses = [rt.status for rt in rendered[3:]]
        self.assertEqual(tail_statuses, [STATUS_ACCEPTED] * len(result.accepted) + [STATUS_BONUS])

    def test_session_finishes_once_enough_tokens_generated(self):
        session = make_session(target_seed=0, max_new_tokens=6)

        self.assertFalse(session.is_finished)
        session.advance()
        self.assertFalse(session.is_finished)
        session.advance()
        self.assertTrue(session.is_finished)

    def test_advance_after_finished_raises(self):
        session = make_session(target_seed=0, max_new_tokens=6)
        session.advance()
        session.advance()
        self.assertTrue(session.is_finished)
        with self.assertRaises(RuntimeError):
            session.advance()


class TestSteppingSessionAdvanceRejection(unittest.TestCase):
    def test_advance_tags_correction_when_target_disagrees(self):
        session = make_session(target_seed=5, max_new_tokens=6)

        result = session.advance()

        self.assertEqual(result.accepted, ())
        self.assertIsNotNone(result.correction)
        self.assertIsNone(result.bonus)

        rendered = session.rendered_tokens()
        self.assertEqual(len(rendered), 4)
        self.assertEqual(rendered[-1].status, STATUS_CORRECTED)
        self.assertEqual(rendered[-1].token_id, result.correction)

    def test_decoder_acceptance_rate_reflects_history(self):
        session = make_session(target_seed=5, max_new_tokens=6)
        session.advance()

        self.assertEqual(session.decoder.num_proposed, 4)
        self.assertEqual(session.decoder.num_accepted, 0)
        self.assertEqual(session.decoder.acceptance_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
