"""Byte-level Byte Pair Encoding (BPE) tokenizer.

A zero-dependency implementation of byte-level BPE:

* The base vocabulary is the 256 possible byte values, so *any* text
  (encoded as UTF-8 bytes) can be represented.  There is no
  out-of-vocabulary (OOV) case.
* Training repeatedly merges the most frequent adjacent pair of tokens
  until the requested vocabulary size is reached.
* Special tokens (e.g. ``<|endoftext|>``) are treated atomically: they
  are never split and never take part in merges.
* The learned merges and vocabulary serialize to plain JSON.

Token id layout
---------------
``0`` .. ``255``
    Single bytes.  Token id ``b`` stands for the one-byte sequence
    ``bytes([b])``.
``256`` .. ``256 + len(merges) - 1``
    Merged tokens, in merge order.  Merge ``i`` creates token
    ``256 + i`` whose byte sequence is the concatenation of its two
    constituent tokens.
``256 + len(merges)`` ..
    Special tokens, in the order they were declared.

Example
-------
>>> tok = BPETokenizer.train(["hello world, hello bpe"], vocab_size=280)
>>> ids = tok.encode("hello")
>>> tok.decode(ids)
'hello'
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

__all__ = ["BPETokenizer"]

Pair = Tuple[int, int]

_FORMAT_VERSION = 1
_BASE_VOCAB_SIZE = 256


def _validate_special_tokens(special_tokens: Optional[Sequence[str]]) -> List[str]:
    """Return a de-duplicated list of special tokens, validating input."""
    if not special_tokens:
        return []
    seen: Set[str] = set()
    result: List[str] = []
    for tok in special_tokens:
        if not isinstance(tok, str) or tok == "":
            raise ValueError("special tokens must be non-empty strings")
        if tok in seen:
            raise ValueError(f"duplicate special token: {tok!r}")
        seen.add(tok)
        result.append(tok)
    return result


class BPETokenizer:
    """A byte-level BPE tokenizer.

    Parameters
    ----------
    merges:
        Ordered merge rules.  Each rule is a pair of token ids
        ``(a, b)`` meaning "replace every adjacent ``a, b`` with the
        new token created by this rule".  Rules are applied in order,
        so earlier rules have higher priority during encoding.
    special_tokens:
        Strings that must always be encoded as a single token and
        never split, e.g. ``["<|endoftext|>", "<|pad|>"]``.

    Notes
    -----
    Prefer :meth:`train` to learn merges from a corpus, or
    :meth:`load` to restore a saved tokenizer.  Direct construction
    is useful for tests and for hand-built merge tables.
    """

    def __init__(
        self,
        merges: Optional[Sequence[Pair]] = None,
        special_tokens: Optional[Sequence[str]] = None,
    ) -> None:
        self._special_tokens: List[str] = _validate_special_tokens(special_tokens)
        self._merges: List[Pair] = []
        self._vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(_BASE_VOCAB_SIZE)}

        for merge in merges or []:
            a, b = merge
            if a not in self._vocab or b not in self._vocab:
                raise ValueError(
                    f"merge ({a}, {b}) references a token id that does not "
                    f"exist yet; merges must be ordered so constituents "
                    f"come before the tokens built from them"
                )
            new_id = _BASE_VOCAB_SIZE + len(self._merges)
            self._vocab[new_id] = self._vocab[a] + self._vocab[b]
            self._merges.append((int(a), int(b)))

        # rank[pair] = position in merge order (lower merges first).
        self._ranks: Dict[Pair, int] = {pair: i for i, pair in enumerate(self._merges)}
        self._rebuild_special_index()

    # ------------------------------------------------------------------
    # Construction / training
    # ------------------------------------------------------------------

    def _rebuild_special_index(self) -> None:
        offset = _BASE_VOCAB_SIZE + len(self._merges)
        self._special_to_id: Dict[str, int] = {
            tok: offset + i for i, tok in enumerate(self._special_tokens)
        }
        self._id_to_special: Dict[int, str] = {
            idx: tok for tok, idx in self._special_to_id.items()
        }
        # Longest first so overlapping specials match greedily,
        # e.g. "<|end|>" wins over "<|end" at the same position.
        self._specials_by_length: List[str] = sorted(
            self._special_tokens, key=len, reverse=True
        )

    @classmethod
    def train(
        cls,
        corpus: Union[str, Iterable[str]],
        vocab_size: int = 1000,
        special_tokens: Optional[Sequence[str]] = None,
        min_frequency: int = 2,
    ) -> "BPETokenizer":
        """Learn BPE merges from *corpus*.

        Parameters
        ----------
        corpus:
            Training text: either a single string or an iterable of
            strings (documents / lines).  Merges never cross the
            boundary between two iterable items.
        vocab_size:
            Total vocabulary size to aim for, counting the 256 base
            byte tokens and the special tokens.  Training stops early
            if no pair occurs at least ``min_frequency`` times.
        special_tokens:
            Special tokens to reserve ids for.  Occurrences in the
            corpus are excluded from merge learning.
        min_frequency:
            A pair must occur at least this many times to be merged.

        Returns
        -------
        BPETokenizer
            A tokenizer whose merges were learned from *corpus*.
            Training is deterministic: ties in pair frequency are
            broken by choosing the lexicographically smallest pair.
        """
        specials = _validate_special_tokens(special_tokens)
        if vocab_size < _BASE_VOCAB_SIZE + len(specials):
            raise ValueError(
                f"vocab_size={vocab_size} is too small: it must cover the "
                f"256 base byte tokens plus {len(specials)} special token(s)"
            )
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1")

        texts: List[str] = [corpus] if isinstance(corpus, str) else list(corpus)
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("corpus items must be strings")

        # A throwaway tokenizer supplies the special-token splitting.
        splitter = cls(special_tokens=specials)
        sequences: List[List[int]] = []
        for text in texts:
            for segment, is_special in splitter._split_specials(text, specials):
                if is_special or segment == "":
                    continue
                sequences.append(list(segment.encode("utf-8")))

        merges: List[Pair] = []
        target_merges = vocab_size - _BASE_VOCAB_SIZE - len(specials)

        while len(merges) < target_merges:
            counts: Counter = Counter()
            for seq in sequences:
                for i in range(len(seq) - 1):
                    counts[(seq[i], seq[i + 1])] += 1
            if not counts:
                break
            # Highest count wins; ties break to the smallest pair so
            # that training is fully deterministic.
            best_pair, best_count = min(
                counts.items(), key=lambda item: (-item[1], item[0])
            )
            if best_count < min_frequency:
                break
            new_id = _BASE_VOCAB_SIZE + len(merges)
            merges.append(best_pair)
            sequences = [cls._merge_sequence(seq, best_pair, new_id) for seq in sequences]

        return cls(merges=merges, special_tokens=specials)

    @staticmethod
    def _merge_sequence(seq: List[int], pair: Pair, new_id: int) -> List[int]:
        """Replace every non-overlapping occurrence of *pair* in *seq*."""
        a, b = pair
        merged: List[int] = []
        i = 0
        while i < len(seq):
            if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
                merged.append(new_id)
                i += 2
            else:
                merged.append(seq[i])
                i += 1
        return merged

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def merges(self) -> List[Pair]:
        """The ordered merge rules (a copy)."""
        return list(self._merges)

    @property
    def special_tokens(self) -> List[str]:
        """The special tokens, in declaration order (a copy)."""
        return list(self._special_tokens)

    @property
    def vocab(self) -> Dict[int, bytes]:
        """Map of token id -> byte sequence for non-special tokens."""
        return dict(self._vocab)

    @property
    def vocab_size(self) -> int:
        """Total number of tokens, including special tokens."""
        return _BASE_VOCAB_SIZE + len(self._merges) + len(self._special_tokens)

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return (
            f"BPETokenizer(vocab_size={self.vocab_size}, "
            f"merges={len(self._merges)}, "
            f"special_tokens={self._special_tokens!r})"
        )

    def token_to_id(self, token: Union[bytes, str]) -> Optional[int]:
        """Return the id for a byte sequence or special token, if any."""
        if isinstance(token, str):
            return self._special_to_id.get(token)
        for idx, piece in self._vocab.items():
            if piece == token:
                return idx
        return None

    def id_to_token(self, token_id: int) -> Union[bytes, str]:
        """Return the byte sequence (or special string) for *token_id*."""
        if token_id in self._id_to_special:
            return self._id_to_special[token_id]
        if token_id in self._vocab:
            return self._vocab[token_id]
        raise ValueError(f"unknown token id: {token_id}")

    # ------------------------------------------------------------------
    # Encoding / decoding
    # ------------------------------------------------------------------

    def _split_specials(
        self, text: str, active_specials: Sequence[str]
    ) -> List[Tuple[str, bool]]:
        """Split *text* into ``(segment, is_special)`` pieces.

        Matching is greedy longest-first at each position, so when two
        special tokens could match, the longer one wins.
        """
        if not active_specials:
            return [(text, False)] if text else []
        ordered = sorted(active_specials, key=len, reverse=True)
        pieces: List[Tuple[str, bool]] = []
        buf: List[str] = []
        i = 0
        while i < len(text):
            matched: Optional[str] = None
            for special in ordered:
                if text.startswith(special, i):
                    matched = special
                    break
            if matched is None:
                buf.append(text[i])
                i += 1
            else:
                if buf:
                    pieces.append(("".join(buf), False))
                    buf = []
                pieces.append((matched, True))
                i += len(matched)
        if buf:
            pieces.append(("".join(buf), False))
        return pieces

    def _encode_bytes(self, data: bytes) -> List[int]:
        """Encode raw bytes by applying merges in rank order."""
        seq = list(data)
        while len(seq) >= 2:
            # Find the present pair with the lowest merge rank.
            best_rank: Optional[int] = None
            best_pair: Optional[Pair] = None
            for i in range(len(seq) - 1):
                rank = self._ranks.get((seq[i], seq[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = (seq[i], seq[i + 1])
            if best_pair is None:
                break
            seq = self._merge_sequence(seq, best_pair, _BASE_VOCAB_SIZE + best_rank)
        return seq

    def encode(
        self,
        text: str,
        allowed_special: Optional[Iterable[str]] = None,
    ) -> List[int]:
        """Encode *text* into a list of token ids.

        Parameters
        ----------
        text:
            Any Unicode string.  Byte-level encoding means every
            string is encodable; there is no unknown-token fallback.
        allowed_special:
            Which special tokens to treat atomically.  ``None`` (the
            default) allows all of this tokenizer's special tokens;
            pass an empty collection to encode special-token strings
            as ordinary text.  Names that are not special tokens of
            this tokenizer raise ``ValueError``.
        """
        if not isinstance(text, str):
            raise TypeError("encode() expects a string")
        if allowed_special is None:
            active = list(self._special_tokens)
        else:
            active = list(allowed_special)
            unknown = [t for t in active if t not in self._special_to_id]
            if unknown:
                raise ValueError(f"not special tokens of this tokenizer: {unknown!r}")

        ids: List[int] = []
        for segment, is_special in self._split_specials(text, active):
            if is_special:
                ids.append(self._special_to_id[segment])
            else:
                ids.extend(self._encode_bytes(segment.encode("utf-8")))
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        """Decode token ids back into a string.

        Byte sequences from consecutive tokens are concatenated and
        decoded as UTF-8.  Invalid UTF-8 arising from arbitrary id
        sequences is replaced with U+FFFD rather than raising;
        unknown ids raise ``ValueError``.
        """
        chunks: List[bytes] = []
        for token_id in ids:
            if token_id in self._id_to_special:
                chunks.append(self._id_to_special[token_id].encode("utf-8"))
            elif token_id in self._vocab:
                chunks.append(self._vocab[token_id])
            else:
                raise ValueError(f"unknown token id: {token_id}")
        return b"".join(chunks).decode("utf-8", errors="replace")

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict:
        """Return a JSON-serializable dict describing this tokenizer."""
        return {
            "version": _FORMAT_VERSION,
            "vocab_size": self.vocab_size,
            "merges": [[a, b] for a, b in self._merges],
            "vocab": {str(idx): piece.hex() for idx, piece in sorted(self._vocab.items())},
            "special_tokens": list(self._special_tokens),
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "BPETokenizer":
        """Rebuild a tokenizer from :meth:`to_dict` output."""
        if not isinstance(data, dict):
            raise ValueError("tokenizer data must be a JSON object")
        version = data.get("version")
        if version != _FORMAT_VERSION:
            raise ValueError(f"unsupported tokenizer format version: {version!r}")
        merges = [(int(a), int(b)) for a, b in data.get("merges", [])]
        tokenizer = cls(merges=merges, special_tokens=data.get("special_tokens", []))

        saved_vocab = data.get("vocab")
        if saved_vocab is not None:
            expected = {str(idx): piece.hex() for idx, piece in tokenizer._vocab.items()}
            if dict(saved_vocab) != expected:
                raise ValueError("saved vocab is inconsistent with saved merges")
        if "vocab_size" in data and int(data["vocab_size"]) != tokenizer.vocab_size:
            raise ValueError("saved vocab_size is inconsistent with merges/specials")
        return tokenizer

    def save(self, path: Union[str, Path]) -> Path:
        """Save this tokenizer as JSON to *path*; returns the path."""
        out = Path(path)
        out.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return out

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BPETokenizer":
        """Load a tokenizer previously written by :meth:`save`."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
