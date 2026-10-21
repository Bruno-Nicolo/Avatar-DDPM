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


def caption_from_attributes(attributes: dict[str, int]) -> str:
    """Describe all 18 metadata values with fixed visual phrases."""

    if len(attributes.keys()) != 18:
        raise ValueError("Caption attributes must contain 18 attributes")
    parts = []
    for name, variants in ATTRIBUTE_VARIANTS.items():
        value = attributes[name]
        if not 0 <= value < variants:
            raise ValueError(f"Invalid {name} value: {value!r}")
        parts.append(ATTRIBUTE_LABELS[name][value])
    return "a cartoon avatar with " + ", ".join(parts) + "."


def tokenize(text: str) -> list[str]:
    """Lowercase and split words, commas, and periods."""

    normalized = text.lower()
    tokens = TOKEN_PATTERN.findall(normalized)
    if TOKEN_PATTERN.sub("", normalized).strip():
        raise ValueError(f"Unsupported prompt characters in {text!r}")
    if not tokens:
        raise ValueError("Prompt is empty")
    return tokens


def maximum_caption_length() -> int:
    """Count tokens for the longest combination of all attribute values, with BOS/EOS."""

    longest_values = {}
    for name, labels in ATTRIBUTE_LABELS.items():
        longest_value = max(labels, key=lambda label: len(tokenize(label)))
        longest_values[name] = labels.index(longest_value)

    caption = caption_from_attributes(longest_values)
    caption_tokens = tokenize(caption)
    return len(caption_tokens) + 2


@dataclass(frozen=True)
class Vocabulary:
    """Training-only token mapping with capacity for every structured caption."""

    tokens: tuple[str, ...]
    max_length: int

    @classmethod
    def from_training_captions(cls, captions: Iterable[str]) -> "Vocabulary":
        tokenized = [tokenize(caption) for caption in captions]
        if not tokenized:
            raise ValueError("Cannot build a vocabulary without training captions")
        counts = Counter(token for sequence in tokenized for token in sequence)
        learned = tuple(sorted(counts, key=lambda token: (-counts[token], token)))
        max_length = maximum_caption_length()
        if any(len(sequence) + 2 > max_length for sequence in tokenized):
            raise ValueError(f"Training caption exceeds structured prompt capacity of {max_length} tokens")
        return cls(SPECIAL_TOKENS + learned, max_length)

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        """Load the fixed tokenizer used by a training or sampling run."""

        saved = json.loads(path.read_text(encoding="utf-8"))
        tokens = tuple(saved["tokens"])
        max_length = saved["max_length"]
        
        return cls(tokens, max_length)

    @property
    def token_to_id(self) -> dict[str, int]:
        """Map each token to a unique integer ID for model input."""
        return {token: index for index, token in enumerate(self.tokens)}

    def encode(self, prompt: str) -> tuple[np.ndarray, np.ndarray]:
        """Return fixed-length IDs and a mask that marks real tokens, including BOS/EOS.

        BOS/EOS mark the caption boundaries; padding only fills unused positions.
        Unknown words retain their position as <unk>; long prompts are rejected.
        """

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
