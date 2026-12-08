# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-08

### Added

- Byte-level BPE tokenizer (`BPETokenizer`) with no third-party dependencies.
- `BPETokenizer.train(...)` to learn merges from a string or iterable of
  strings, with configurable `vocab_size` and `min_frequency`.
- Deterministic training: frequency ties break to the smallest pair.
- `encode` / `decode` with exact round-trips for arbitrary Unicode text;
  the 256-byte base vocabulary means there is no OOV case.
- Special tokens treated atomically (never split, never merged), with
  greedy longest-match splitting and an `allowed_special` override.
- JSON serialization (`save` / `load`, `to_dict` / `from_dict`) storing
  merges, vocabulary, and special tokens, with consistency checks on load.
- `token_to_id` / `id_to_token` helpers and `vocab`, `merges`,
  `special_tokens`, `vocab_size` properties.
- `unittest` test suite covering round-trips, merge order, rare bytes,
  empty input, special tokens, serialization, and training determinism.
