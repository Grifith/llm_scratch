"""Character-level tokenizer.

Every distinct character in the training text becomes one token. Two special
tokens are reserved at the start of the vocabulary:

    id 0  <pad>  used to pad the last, shorter validation window; ignored by the loss
    id 1  <unk>  any character that never appeared in the training split

A character tokenizer keeps the vocabulary tiny (~60-80 ids for English text),
which keeps the embedding and output layers small enough for CPU training. The
price is long sequences: one token per character instead of per word piece.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = (PAD_TOKEN, UNK_TOKEN)
PAD_ID = 0
UNK_ID = 1
UNK_DISPLAY = "\ufffd"  # shown when decoding an <unk> id

_FORMAT = "tinygpt-char-tokenizer"
_FORMAT_VERSION = 1


class CharTokenizer:
    """Maps single characters <-> integer ids."""

    def __init__(self, chars: Iterable[str]):
        chars = list(chars)
        for c in chars:
            if len(c) != 1:
                raise ValueError(f"vocabulary entries must be single characters, got {c!r}")
        if len(set(chars)) != len(chars):
            raise ValueError("vocabulary contains duplicate characters")
        self.chars = chars
        # itos: "id to string", stoi: "string to id"
        self.itos = list(SPECIAL_TOKENS) + chars
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.pad_id = PAD_ID
        self.unk_id = UNK_ID

    @classmethod
    def fit(cls, text: str) -> "CharTokenizer":
        """Build the vocabulary from text. Sorting makes the ids deterministic."""
        if not text:
            raise ValueError("cannot fit a tokenizer on empty text")
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        """Characters not in the vocabulary map to <unk>."""
        return [self.stoi.get(c, self.unk_id) for c in text]

    def decode(self, ids: Iterable[int]) -> str:
        """<pad> decodes to nothing; <unk> decodes to U+FFFD."""
        out = []
        for i in ids:
            i = int(i)
            if i == self.pad_id:
                continue
            if i == self.unk_id:
                out.append(UNK_DISPLAY)
            elif 0 <= i < self.vocab_size:
                out.append(self.itos[i])
            else:
                raise ValueError(f"token id {i} is outside the vocabulary (size {self.vocab_size})")
        return "".join(out)

    def count_unknown(self, text: str) -> int:
        return sum(1 for c in text if c not in self.stoi)

    def save(self, path: str | Path) -> None:
        payload = {
            "format": _FORMAT,
            "format_version": _FORMAT_VERSION,
            "special_tokens": list(SPECIAL_TOKENS),
            "chars": self.chars,
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != _FORMAT:
            raise ValueError(f"{path} is not a tinygpt character tokenizer file")
        if payload.get("format_version") != _FORMAT_VERSION:
            raise ValueError(f"unsupported tokenizer format_version {payload.get('format_version')}")
        if tuple(payload["special_tokens"]) != SPECIAL_TOKENS:
            raise ValueError("tokenizer file has unexpected special tokens")
        return cls(payload["chars"])

    def __eq__(self, other: object) -> bool:
        return isinstance(other, CharTokenizer) and self.itos == other.itos

    def __repr__(self) -> str:
        return f"CharTokenizer(vocab_size={self.vocab_size})"
