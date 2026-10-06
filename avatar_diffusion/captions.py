"""Deterministic attribute captions and a training-only word tokenizer."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.data import ATTRIBUTE_VARIANTS


SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>")
TOKEN_PATTERN = re.compile(r"[a-z]+|[,.]")
CAPTION_STYLES = {
    "full": None,
    "face-pair": ("face_color", "face_shape"),
    "face-pair-hair": ("face_color", "face_shape", "hair"),
}


def caption_from_attributes(attributes: dict[str, int], fields: tuple[str, ...] | None = None) -> str:
    """Describe selected metadata fields in their fixed visual phrases."""

    if attributes.keys() != ATTRIBUTE_VARIANTS.keys():
        raise ValueError("Caption attributes must contain exactly the 18 Cartoon Set fields")
    selected = tuple(ATTRIBUTE_VARIANTS) if fields is None else fields
    if not selected or len(selected) != len(set(selected)) or set(selected) - ATTRIBUTE_VARIANTS.keys():
        raise ValueError("Caption fields must be unique, nonempty Cartoon Set attributes")
    parts = []
    for name in selected:
        value = attributes[name]
        if not 0 <= value < ATTRIBUTE_VARIANTS[name]:
            raise ValueError(f"Invalid {name} value: {value!r}")
        parts.append(ATTRIBUTE_LABELS[name][value])
    return "a cartoon avatar with " + ", ".join(parts) + "."


def tokenize(text: str) -> list[str]:
    """Lowercase and split words, commas, and periods."""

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


def caption_max_length(fields: tuple[str, ...] | None = None) -> int:
    """Bound structured captions, including BOS/EOS, using the longest label per field."""
    attributes = {
        name: max(range(len(labels)), key=lambda index: len(tokenize(labels[index])))
        for name, labels in ATTRIBUTE_LABELS.items()
    }
    return len(tokenize(caption_from_attributes(attributes, fields))) + 2


@dataclass(frozen=True)
class Vocabulary:
    """Training-only token mapping with capacity determined by the caption schema."""

    tokens: tuple[str, ...]
    max_length: int

    @classmethod
    def from_training_captions(cls, captions: Iterable[str], fields: tuple[str, ...] | None = None) -> "Vocabulary":
        tokenized = [tokenize(caption) for caption in captions]
        if not tokenized:
            raise ValueError("Cannot build a vocabulary without training captions")
        counts = Counter(token for sequence in tokenized for token in sequence)
        learned = tuple(sorted(counts, key=lambda token: (-counts[token], token)))
        max_length = caption_max_length(fields)
        if any(len(sequence) + 2 > max_length for sequence in tokenized):
            raise ValueError("Training caption exceeds the caption schema capacity")
        return cls(SPECIAL_TOKENS + learned, max_length)

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        """Load the fixed tokenizer used by a training or sampling run."""

        saved = json.loads(path.read_text(encoding="utf-8"))
        tokens = tuple(saved["tokens"])
        if tokens[: len(SPECIAL_TOKENS)] != SPECIAL_TOKENS or len(tokens) != len(set(tokens)):
            raise ValueError(f"Invalid special tokens or duplicate entries in {path}")
        max_length = saved["max_length"]
        if max_length < 2:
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
        length = len(ids)
        if length > self.max_length:
            raise ValueError(f"Prompt needs {length} tokens; limit is {self.max_length}")
        padding = self.max_length - length
        padded = np.array(ids + [mapping["<pad>"]] * padding)
        mask = np.array([True] * length + [False] * padding)
        return padded, mask
