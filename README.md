# bpe-tokenizer

A zero-dependency, byte-level [Byte Pair Encoding](https://en.wikipedia.org/wiki/Byte_pair_encoding)
(BPE) tokenizer written from scratch in pure Python (3.11+).

Train BPE merges on your own corpus, encode/decode any Unicode text,
reserve atomic special tokens, and save/load the result as plain JSON —
no third-party packages, no native extensions.

## Features

- **Byte-level, so no OOV.** The base vocabulary is all 256 byte values.
  Any string is encoded as UTF-8 bytes first, so every possible text
  round-trips exactly — emoji, CJK, combining marks, control
  characters, rare scripts.
- **Training from scratch.** `BPETokenizer.train(...)` learns merge
  rules from a string or an iterable of strings, with configurable
  `vocab_size` and `min_frequency`. Training is deterministic:
  frequency ties break to the lexicographically smallest pair.
- **Atomic special tokens.** Tokens such as `<|endoftext|>` are never
  split and never participate in merges. Splitting is greedy
  longest-match, and `allowed_special` can disable them per call.
- **JSON serialization.** Merges, vocabulary, and special tokens save
  to a human-readable JSON file and load back with consistency checks.
- **Small, readable core.** One module (`src/bpe_tokenizer/tokenizer.py`),
  standard library only.

## Installation

```bash
git clone <this-repo>
cd bpe-tokenizer
pip install .
```

Or, without installing, add `src/` to your `PYTHONPATH`:

```bash
PYTHONPATH=src python3 your_script.py
```

Requires Python 3.11 or newer. There are no runtime dependencies.

## Quick start

```python
from bpe_tokenizer import BPETokenizer

corpus = [
    "hello world, hello bpe",
    "byte pair encoding merges frequent pairs",
    "hello hello hello world world",
    "the quick brown fox jumps over the lazy dog",
    "tokenization tokenization tokenization",
]

tok = BPETokenizer.train(corpus, vocab_size=320, special_tokens=["<|endoftext|>"])
print(tok)
print("first 5 merges:", tok.merges[:5])

text = "tokenization works"
ids = tok.encode(text)
print(f"encode({text!r}) -> {ids}")
print("tokens:", [tok.id_to_token(i) for i in ids])
print(f"decode -> {tok.decode(ids)!r}")

mixed = "你好，BPE！<|endoftext|>"
mixed_ids = tok.encode(mixed)
print(f"encode({mixed!r}) -> {mixed_ids}")
print(f"round-trip ok: {tok.decode(mixed_ids) == mixed}")

tok.save("tokenizer.json")
loaded = BPETokenizer.load("tokenizer.json")
print("reloaded encode matches:", loaded.encode(text) == ids)
```

Output (produced by actually running the script above):

```
BPETokenizer(vocab_size=288, merges=31, special_tokens=['<|endoftext|>'])
first 5 merges: [(104, 101), (101, 110), (108, 108), (111, 32), (256, 258)]
encode('tokenization works') -> [116, 275, 32, 270, 107, 115]
tokens: [b't', b'okenization', b' ', b'wor', b'k', b's']
decode -> 'tokenization works'
encode('你好，BPE！<|endoftext|>') -> [228, 189, 160, 229, 165, 189, 239, 188, 140, 66, 80, 69, 239, 188, 129, 287]
round-trip ok: True
reloaded encode matches: True
```

Notes on the output:

- `vocab_size=320` was requested but training stopped at 288: once no
  remaining pair occurs at least `min_frequency` (default 2) times,
  there is nothing left worth merging.
- The first merge `(104, 101)` is the byte pair `('h', 'e')` — the
  most frequent adjacent pair in the corpus.
- Unseen Chinese characters fall back to their raw UTF-8 bytes
  (ids 228, 189, 160, …), which is exactly why byte-level BPE has no
  out-of-vocabulary case. The special token `<|endoftext|>` is the
  single id 287.

## How it works

### Token id layout

| Id range | Meaning |
|---|---|
| `0`–`255` | Single bytes: id `b` is `bytes([b])` |
| `256` … `256 + len(merges) - 1` | Merged tokens, in merge order |
| after that | Special tokens, in declaration order |

Merge `i` creates token `256 + i`, whose byte sequence is the
concatenation of its two constituents. Because every token is just a
byte sequence, decoding is concatenation followed by UTF-8 decoding.

### Training

1. Split the corpus on special tokens (their occurrences are excluded
   from learning) and convert each remaining segment to UTF-8 bytes.
2. Count every adjacent token pair across all sequences.
3. Merge the most frequent pair into a new token. Ties break to the
   smallest pair, so training is fully deterministic.
4. Repeat until `vocab_size` is reached or the best pair falls below
   `min_frequency`.

Merges never cross the boundary between two corpus items (documents /
lines) or across a special token.

### Encoding

1. Split the input on special tokens (greedy longest match).
2. For each ordinary segment, start from its UTF-8 bytes and
   repeatedly apply the lowest-rank (earliest-learned) merge present,
   replacing all non-overlapping occurrences, until no merge applies.

Applying merges in rank order — rather than greedily by token length —
is what makes BPE encoding consistent with training.

## API

### `BPETokenizer.train(corpus, vocab_size=1000, special_tokens=None, min_frequency=2)`

Class method. Learns merges from `corpus` (a `str` or iterable of
`str`) and returns a new tokenizer. `vocab_size` counts the 256 base
bytes plus special tokens, and must be at least that large.

### `encode(text, allowed_special=None) -> list[int]`

Encodes any Unicode string. `allowed_special=None` treats all of the
tokenizer's special tokens atomically; pass an empty collection to
encode them as ordinary text, or a subset to allow only some.

### `decode(ids) -> str`

Decodes token ids back to a string. Unknown ids raise `ValueError`.
Byte sequences that do not form valid UTF-8 (only possible from
hand-crafted id lists) decode with U+FFFD replacement characters.

### `save(path)` / `BPETokenizer.load(path)`

Save/load the tokenizer as JSON. `to_dict()` / `from_dict(data)` expose
the same format in memory.

### Properties and helpers

- `vocab_size`, `len(tok)` — total tokens including specials
- `merges` — ordered list of `(int, int)` merge rules
- `vocab` — dict of token id → `bytes` (non-special tokens)
- `special_tokens` — list of special token strings
- `token_to_id(bytes | str) -> int | None`
- `id_to_token(int) -> bytes | str`

You can also build a tokenizer by hand:
`BPETokenizer(merges=[(97, 98)], special_tokens=["<|pad|>"])` creates a
tokenizer where `b"ab"` is token 256. Merges must be ordered so each
constituent id already exists.

## Serialization format

`save()` writes JSON like:

```json
{
  "version": 1,
  "vocab_size": 288,
  "merges": [[104, 101], [101, 110]],
  "vocab": {"0": "00", "1": "01", "97": "61", "256": "6865"},
  "special_tokens": ["<|endoftext|>"]
}
```

Vocabulary values are hex-encoded byte strings (`"6865"` is `b"he"`).
On load, the vocabulary is rebuilt from the merges and checked against
the saved one, so a corrupted or hand-edited file fails loudly instead
of silently producing a different tokenizer.

## Special tokens

```python
tok = BPETokenizer.train(corpus, vocab_size=320,
                         special_tokens=["<|endoftext|>", "<|pad|>"])
tok.encode("hi<|endoftext|>")                       # special token is one id
tok.encode("hi<|endoftext|>", allowed_special=set())  # encoded as plain text
```

Special tokens must be non-empty and unique. When two specials could
match at the same position, the longer one wins.

## Running the tests

```bash
python3 -m unittest discover -s tests -v
```

The suite (38 tests) covers Unicode round-trips, merge-order
correctness, rare/control bytes, empty input, special-token behavior,
serialization round-trips, and training determinism.

## Limitations

- This is a clear, correct reference implementation, not a
  high-throughput one: training is O(vocab × corpus) and encoding
  rescans for the best merge each round. It is comfortable for small
  to medium corpora and for learning/embedding BPE in other tools;
  for production-scale tokenization of large corpora, use a native
  implementation.
- There is no pre-tokenization (e.g. GPT-style regex splitting), so
  merges may span spaces and punctuation. That keeps the algorithm
  simple and fully byte-faithful.

## License

MIT — see [LICENSE](LICENSE).
