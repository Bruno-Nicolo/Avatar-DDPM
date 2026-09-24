"""Deterministic attribute captions and a training-only word tokenizer."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from avatar_diffusion.data import ATTRIBUTE_VARIANTS


SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>")
TOKEN_PATTERN = re.compile(r"[a-z]+|[0-9]+|[,.]")


def caption_from_attributes(attributes: dict[str, int]) -> str:
    """Describe all 18 metadata values in a fixed, reproducible order."""

    if attributes.keys() != ATTRIBUTE_VARIANTS.keys():
        raise ValueError("Caption attributes must contain exactly the 18 Cartoon Set fields")
    parts = []
    for name, variants in ATTRIBUTE_VARIANTS.items():
        value = attributes[name]
        if not isinstance(value, int) or not 0 <= value < variants:
            raise ValueError(f"Invalid {name} value: {value!r}")
        parts.append(f"{name.replace('_', ' ')} {value}")
    return "a cartoon avatar with " + ", ".join(parts) + "."


def tokenize(text: str) -> list[str]:
    """Lowercase and split words, integer values, commas, and periods."""

    normalized = text.lower()
    tokens = []
    cursor = 0
    for match in TOKEN_PATTERN.finditer(normalized):
        if normalized[cursor : match.start()].strip():
            raise ValueError(f"Unsupported prompt characters: {normalized[cursor:match.start()]!r}")
        tokens.append(match.group())
        cursor = match.end()
    if normalized[cursor:].strip():
        raise ValueError(f"Unsupported prompt characters: {normalized[cursor:]!r}")
    if not tokens:
        raise ValueError("Prompt is empty")
    return tokens


@dataclass(frozen=True)
class Vocabulary:
    """A fixed mapping and sequence length learned from training captions."""

    tokens: tuple[str, ...]
    max_length: int

    @classmethod
    def from_training_captions(cls, captions: Iterable[str]) -> "Vocabulary":
        tokenized = [tokenize(caption) for caption in captions]
        if not tokenized:
            raise ValueError("Cannot build a vocabulary without training captions")
        counts = Counter(token for sequence in tokenized for token in sequence)
        learned = tuple(sorted(counts, key=lambda token: (-counts[token], token)))
        return cls(SPECIAL_TOKENS + learned, max(len(sequence) for sequence in tokenized) + 2)

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        """Load the fixed tokenizer used by a training or sampling run."""

        saved = json.loads(path.read_text(encoding="utf-8"))
        tokens = tuple(saved["tokens"])
        if tokens[: len(SPECIAL_TOKENS)] != SPECIAL_TOKENS or len(tokens) != len(set(tokens)):
            raise ValueError(f"Invalid special tokens or duplicate entries in {path}")
        max_length = saved["max_length"]
        if not isinstance(max_length, int) or max_length < 2:
            raise ValueError(f"Invalid maximum length in {path}")
        return cls(tokens, max_length)

    @property
    def token_to_id(self) -> dict[str, int]:
        return {token: index for index, token in enumerate(self.tokens)}

    def encode(self, prompt: str) -> tuple[np.ndarray, np.ndarray]:
        """Return padded token IDs and an attention mask of length max_length."""

        mapping = self.token_to_id
        ids = [mapping["<bos>"]]
        ids.extend(mapping.get(token, mapping["<unk>"]) for token in tokenize(prompt))
        ids.append(mapping["<eos>"])
        if len(ids) > self.max_length:
            raise ValueError(f"Prompt needs {len(ids)} tokens; limit is {self.max_length}")
        mask = np.zeros(self.max_length, dtype=np.bool_)
        mask[: len(ids)] = True
        padded = np.full(self.max_length, mapping["<pad>"], dtype=np.int64)
        padded[: len(ids)] = ids
        return padded, mask
