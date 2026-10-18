"""Lazy manifest datasets and deterministic epoch ordering for training."""

import hashlib
import json
import math
from pathlib import Path

import torch
from torch.utils.data import Dataset, Sampler

from avatar_diffusion.data import IMAGE_SIZE, load_normalized_image, read_attributes
from avatar_diffusion.captions import caption_from_attributes


class AvatarDataset(Dataset):
    """Decode one train/validation image at a time using the existing pixel transform."""

    def __init__(self, manifest_path: Path, data_root: Path, split: str, limit: int | None = None, vocabulary=None,
                 selection: list[str] | None = None):
        if split not in ("train", "validation"):
            raise ValueError("Training tools may only read train and validation splits")
        manifest = json.loads(manifest_path.read_text())
        if manifest["preprocessing"]["image_size"] != IMAGE_SIZE:
            raise ValueError("Expected a 32×32 manifest")
        self.preprocessing = manifest["preprocessing"]
        self.names = sorted(row["image"] for row in manifest["records"] if row["split"] == split)
        if selection is not None:
            if split != "train" or limit is not None:
                raise ValueError("An explicit selection requires train split and no image limit")
            if not selection or len(selection) != len(set(selection)) or not set(selection) <= set(self.names):
                raise ValueError("Selection must contain distinct train images only")
            self.names = sorted(selection)
        if limit is not None:
            if limit < 1 or limit > len(self.names):
                raise ValueError(f"Invalid image limit for {split}: {limit}")
            self.names = self.names[:limit]
        if not self.names or len(self.names) != len(set(self.names)):
            raise ValueError(f"Empty or duplicate {split} image list")
        self._cached_images = None
        self.data_root = data_root
        self.captions = None
        self.encoded = None
        if vocabulary is not None:
            self.captions = [caption_from_attributes(read_attributes((data_root / name).with_suffix(".csv")))
                             for name in self.names]
            self.encoded = [tuple(torch.from_numpy(value) for value in vocabulary.encode(caption))
                            for caption in self.captions]

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image = (self._cached_images[index] if self._cached_images is not None else
                 torch.from_numpy(load_normalized_image(self.data_root / self.names[index])))
        if self.encoded is None:
            return image
        ids, valid = self.encoded[index]
        return image, ids, valid

    def cache_images(self):
        """Cache the same normalized pixels in RAM for repeated local training epochs."""
        if self._cached_images is not None:
            return
        self._cached_images = torch.stack([torch.from_numpy(load_normalized_image(self.data_root / name))
                                           for name in self.names])

    def fingerprint(self) -> str:
        """Hash selected source contents without caching decoded images or reading test files."""
        digest = hashlib.sha256()
        for name in self.names:
            digest.update(name.encode() + b"\0")
            digest.update(hashlib.sha256((self.data_root / name).read_bytes()).digest())
            if self.encoded is not None:
                digest.update(hashlib.sha256((self.data_root / name).with_suffix(".csv").read_bytes()).digest())
        return digest.hexdigest()


class EpochBatchSampler(Sampler):
    """Shuffle each epoch without replacement and track only consumed batches.

    The trainer calls advance after a successful optimizer update. Iteration itself
    never advances checkpoint state, so restarting a loader cannot skip images.
    """

    def __init__(self, size: int, batch_size: int, seed: int):
        self.size, self.batch_size, self.seed = size, batch_size, seed
        self.epoch, self.next_batch = 0, 0

    def __iter__(self):
        order = torch.randperm(self.size, generator=torch.Generator().manual_seed(self.seed + self.epoch)).tolist()
        for offset in range(self.next_batch * self.batch_size, self.size, self.batch_size):
            yield order[offset:offset + self.batch_size]

    def __len__(self) -> int:
        return math.ceil(self.size / self.batch_size) - self.next_batch

    def advance(self) -> None:
        self.next_batch += 1
        if self.next_batch == math.ceil(self.size / self.batch_size):
            self.epoch += 1
            self.next_batch = 0

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "next_batch": self.next_batch}

    def load_state_dict(self, state: dict) -> None:
        if state["epoch"] < 0 or not 0 <= state["next_batch"] < math.ceil(self.size / self.batch_size):
            raise ValueError("Invalid sampler cursor")
        self.epoch, self.next_batch = state["epoch"], state["next_batch"]
