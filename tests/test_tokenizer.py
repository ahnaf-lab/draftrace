import unittest

from draftrace.tokenizer import CharTokenizer


class TestCharTokenizer(unittest.TestCase):
    def test_round_trip(self):
        tok = CharTokenizer("hello world")
        ids = tok.encode("hello")
        self.assertEqual(tok.decode(ids), "hello")

    def test_vocab_is_sorted_unique_chars(self):
        tok = CharTokenizer("baab")
        self.assertEqual(tok.itos, ["a", "b"])
        self.assertEqual(tok.vocab_size, 2)

    def test_same_text_gives_same_vocab(self):
        tok1 = CharTokenizer("the quick fox")
        tok2 = CharTokenizer("the quick fox")
        self.assertEqual(tok1.itos, tok2.itos)
        self.assertEqual(tok1.stoi, tok2.stoi)

    def test_unknown_char_raises(self):
        tok = CharTokenizer("abc")
        with self.assertRaises(ValueError):
            tok.encode("z")

    def test_empty_text_raises(self):
        with self.assertRaises(ValueError):
            CharTokenizer("")


if __name__ == "__main__":
    unittest.main()
