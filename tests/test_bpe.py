"""Tests for bpe_tokenizer.BPETokenizer.

Run from the repository root:

    python3 -m unittest discover -s tests -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bpe_tokenizer import BPETokenizer  # noqa: E402

CORPUS = [
    "hello world, hello bpe",
    "byte pair encoding merges frequent pairs",
    "hello hello hello world world",
    "the quick brown fox jumps over the lazy dog",
    "tokenization tokenization tokenization",
]


def trained(vocab_size=320, **kwargs):
    return BPETokenizer.train(CORPUS, vocab_size=vocab_size, **kwargs)


class TestRoundTrip(unittest.TestCase):
    def test_ascii_roundtrip(self):
        tok = trained()
        for text in ["hello world", "the quick brown fox", "aaaa bbbb"]:
            self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_unicode_roundtrip(self):
        tok = trained()
        samples = [
            "你好，世界！这是一个测试。",
            "こんにちは世界",
            "Привет, мир",
            "héllo wörld — café ☕",
            "emoji: 😀🚀🎉 and flags 🇨🇳🇺🇸",
            "combining: é à ö",
            "mixed 混合 text テスト 123 !@#",
        ]
        for text in samples:
            with self.subTest(text=text):
                self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_roundtrip_without_training(self):
        # A tokenizer with no merges is a pure byte tokenizer and must
        # still round-trip everything.
        tok = BPETokenizer()
        for text in ["plain ascii", "日本語テスト", "🎉🎉🎉"]:
            self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_all_byte_values_via_latin1_controls(self):
        tok = trained()
        # Control characters and DEL encode to single bytes 0x00-0x7F;
        # characters above U+00FF exercise multi-byte UTF-8 sequences
        # with high bytes.
        text = "".join(chr(i) for i in range(0x00, 0x80))
        self.assertEqual(tok.decode(tok.encode(text)), text)
        high = "".join(chr(i) for i in range(0x800, 0x900))
        self.assertEqual(tok.decode(tok.encode(high)), high)

    def test_long_text_roundtrip(self):
        tok = trained(vocab_size=400)
        text = ("Byte pair encoding is simple and effective. " * 50) + "结尾。"
        self.assertEqual(tok.decode(tok.encode(text)), text)


class TestEmptyAndEdgeInput(unittest.TestCase):
    def test_empty_encode(self):
        self.assertEqual(trained().encode(""), [])

    def test_empty_decode(self):
        self.assertEqual(trained().decode([]), "")

    def test_whitespace_only(self):
        tok = trained()
        for text in [" ", "   ", "\n\t\r\n", "\u00a0"]:
            self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_encode_rejects_non_string(self):
        with self.assertRaises(TypeError):
            trained().encode(b"bytes are not str")  # type: ignore[arg-type]

    def test_decode_unknown_id_raises(self):
        tok = trained()
        with self.assertRaises(ValueError):
            tok.decode([tok.vocab_size + 100])


class TestMerges(unittest.TestCase):
    def test_most_frequent_pair_merges_first(self):
        # "ab" occurs 4 times, "bc" 0 times as a pair after counting:
        # corpus "abababab": pairs are ab x4, ba x3 -> (a, b) first.
        tok = BPETokenizer.train(["abababab"], vocab_size=258, min_frequency=1)
        self.assertEqual(tok.merges[0], (ord("a"), ord("b")))

    def test_merge_order_respected_in_encoding(self):
        # Hand-built merges: first merge "ab" -> 256, then merge
        # (256, "c") -> 257, so "abc" must become the single token 257.
        tok = BPETokenizer(merges=[(ord("a"), ord("b")), (256, ord("c"))])
        self.assertEqual(tok.encode("abc"), [257])
        self.assertEqual(tok.encode("ab"), [256])
        self.assertEqual(tok.decode([257]), "abc")

    def test_earlier_merge_wins_over_later(self):
        # Merges: "bc" first (256), then "ab" (257). Encoding "abc"
        # must apply the earlier "bc" merge, giving [a, 256], and
        # never form token 257 from this input.
        tok = BPETokenizer(merges=[(ord("b"), ord("c")), (ord("a"), ord("b"))])
        self.assertEqual(tok.encode("abc"), [ord("a"), 256])

    def test_non_overlapping_merge(self):
        # "aaa" with merge (a, a): left-to-right non-overlapping
        # merging yields [256, a], not [a, 256].
        tok = BPETokenizer(merges=[(ord("a"), ord("a"))])
        self.assertEqual(tok.encode("aaa"), [256, ord("a")])
        self.assertEqual(tok.encode("aaaa"), [256, 256])

    def test_training_reduces_token_count(self):
        tok = trained(vocab_size=400)
        text = "hello hello hello tokenization"
        self.assertLess(len(tok.encode(text)), len(text.encode("utf-8")))

    def test_vocab_size_respected(self):
        tok = BPETokenizer.train(CORPUS, vocab_size=300)
        self.assertLessEqual(tok.vocab_size, 300)
        self.assertEqual(tok.vocab_size, 256 + len(tok.merges))

    def test_vocab_size_too_small_raises(self):
        with self.assertRaises(ValueError):
            BPETokenizer.train(CORPUS, vocab_size=100)

    def test_min_frequency_stops_training(self):
        # Every pair in this corpus is unique, so min_frequency=2
        # must stop training immediately with zero merges.
        tok = BPETokenizer.train(["abcdefg"], vocab_size=300, min_frequency=2)
        self.assertEqual(tok.merges, [])


class TestTrainingDeterminism(unittest.TestCase):
    def test_same_corpus_same_merges(self):
        first = trained(vocab_size=350)
        second = trained(vocab_size=350)
        self.assertEqual(first.merges, second.merges)
        self.assertEqual(first.vocab, second.vocab)

    def test_tie_break_is_deterministic(self):
        # "ab" and "cd" both occur twice; the smaller pair (a, b)
        # must be merged first.
        tok = BPETokenizer.train(["abcdab cd"], vocab_size=257, min_frequency=1)
        # pairs: ab x2, bc x1, cd x2, "d " x1, " c" x1 -> tie ab/cd
        self.assertEqual(tok.merges[0], (ord("a"), ord("b")))

    def test_training_accepts_single_string(self):
        tok = BPETokenizer.train("hello hello hello", vocab_size=270)
        self.assertEqual(tok.decode(tok.encode("hello")), "hello")


class TestSpecialTokens(unittest.TestCase):
    def setUp(self):
        self.tok = BPETokenizer.train(
            CORPUS, vocab_size=320, special_tokens=["<|endoftext|>", "<|pad|>"]
        )

    def test_special_token_is_atomic(self):
        ids = self.tok.encode("hello<|endoftext|>world")
        special_id = self.tok.token_to_id("<|endoftext|>")
        self.assertIn(special_id, ids)
        # Exactly one token covers the whole special string.
        self.assertEqual(ids.count(special_id), 1)
        self.assertEqual(self.tok.decode(ids), "hello<|endoftext|>world")

    def test_special_ids_come_after_merges(self):
        expected = 256 + len(self.tok.merges)
        self.assertEqual(self.tok.token_to_id("<|endoftext|>"), expected)
        self.assertEqual(self.tok.token_to_id("<|pad|>"), expected + 1)
        self.assertEqual(self.tok.vocab_size, expected + 2)

    def test_special_token_roundtrip(self):
        text = "<|pad|>hello<|endoftext|><|pad|>"
        self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_allowed_special_empty_disables_specials(self):
        ids = self.tok.encode("<|endoftext|>", allowed_special=set())
        self.assertNotIn(self.tok.token_to_id("<|endoftext|>"), ids)
        self.assertEqual(self.tok.decode(ids), "<|endoftext|>")

    def test_unknown_allowed_special_raises(self):
        with self.assertRaises(ValueError):
            self.tok.encode("hi", allowed_special=["<|nope|>"])

    def test_longest_special_wins(self):
        tok = BPETokenizer(special_tokens=["<|end", "<|end|>"])
        ids = tok.encode("<|end|>")
        self.assertEqual(ids, [tok.token_to_id("<|end|>")])

    def test_specials_excluded_from_training_merges(self):
        # The special string contains "aa" repeatedly; if it leaked
        # into training, (a, a) merges could form across it. Training
        # text outside specials has no repeated pairs.
        tok = BPETokenizer.train(
            ["xy<|aaaa|>zw<|aaaa|>"],
            vocab_size=300,
            special_tokens=["<|aaaa|>"],
            min_frequency=2,
        )
        self.assertEqual(tok.merges, [])

    def test_empty_or_duplicate_special_rejected(self):
        with self.assertRaises(ValueError):
            BPETokenizer(special_tokens=[""])
        with self.assertRaises(ValueError):
            BPETokenizer(special_tokens=["<|x|>", "<|x|>"])


class TestSerialization(unittest.TestCase):
    def test_save_load_roundtrip(self):
        tok = trained(vocab_size=330, special_tokens=["<|endoftext|>"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            tok.save(path)
            loaded = BPETokenizer.load(path)
        self.assertEqual(loaded.merges, tok.merges)
        self.assertEqual(loaded.vocab, tok.vocab)
        self.assertEqual(loaded.special_tokens, tok.special_tokens)
        text = "hello 世界<|endoftext|>"
        self.assertEqual(loaded.encode(text), tok.encode(text))
        self.assertEqual(loaded.decode(loaded.encode(text)), text)

    def test_saved_file_is_valid_json_with_expected_keys(self):
        tok = trained(vocab_size=280)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            tok.save(path)
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["version"], 1)
        self.assertIn("merges", data)
        self.assertIn("vocab", data)
        self.assertIn("special_tokens", data)
        self.assertEqual(data["vocab_size"], tok.vocab_size)
        # Vocab values are hex-encoded byte strings.
        self.assertEqual(bytes.fromhex(data["vocab"]["97"]), b"a")

    def test_dict_roundtrip(self):
        tok = trained(vocab_size=300)
        clone = BPETokenizer.from_dict(tok.to_dict())
        self.assertEqual(clone.merges, tok.merges)
        self.assertEqual(clone.encode("hello world"), tok.encode("hello world"))

    def test_load_rejects_inconsistent_vocab(self):
        tok = trained(vocab_size=280)
        data = tok.to_dict()
        data["vocab"]["256"] = "00"
        with self.assertRaises(ValueError):
            BPETokenizer.from_dict(data)

    def test_load_rejects_bad_version(self):
        data = trained(vocab_size=280).to_dict()
        data["version"] = 999
        with self.assertRaises(ValueError):
            BPETokenizer.from_dict(data)


class TestVocabHelpers(unittest.TestCase):
    def test_base_vocab_is_all_bytes(self):
        tok = BPETokenizer()
        self.assertEqual(len(tok), 256)
        for i in range(256):
            self.assertEqual(tok.id_to_token(i), bytes([i]))

    def test_token_to_id_and_back(self):
        tok = BPETokenizer(merges=[(ord("a"), ord("b"))])
        self.assertEqual(tok.token_to_id(b"ab"), 256)
        self.assertEqual(tok.id_to_token(256), b"ab")
        self.assertIsNone(tok.token_to_id(b"not a token"))

    def test_invalid_merge_order_rejected(self):
        # Merge referencing token 300 before it exists.
        with self.assertRaises(ValueError):
            BPETokenizer(merges=[(300, ord("a"))])

    def test_decode_invalid_utf8_ids_replaces(self):
        # Byte 0xFF alone is not valid UTF-8; decode must not crash.
        tok = BPETokenizer()
        self.assertEqual(tok.decode([0xFF]), "\ufffd")


if __name__ == "__main__":
    unittest.main()
