"""Lazy manifest datasets and deterministic epoch ordering for training."""

import hashlib
import json
import math
from pathlib import Path

import torch
from torch.utils.data import Dataset, Sampler

from avatar_diffusion.data import IMAGE_SIZE, load_normalized_image


class AvatarDataset(Dataset):
    """Decode one train/validation image at a time using the existing pixel transform."""

    def __init__(self, manifest_path: Path, data_root: Path, split: str, limit: int | None = None):
        if split not in ("train", "validation"):
            raise ValueError("Training tools may only read train and validation splits")
        manifest = json.loads(manifest_path.read_text())
        if manifest["preprocessing"]["image_size"] != IMAGE_SIZE:
            raise ValueError("Expected a 32×32 manifest")
        self.preprocessing = manifest["preprocessing"]
        self.names = sorted(row["image"] for row in manifest["records"] if row["split"] == split)
        if limit is not None:
            if limit < 1 or limit > len(self.names):
                raise ValueError(f"Invalid image limit for {split}: {limit}")
            self.names = self.names[:limit]
        if not self.names or len(self.names) != len(set(self.names)):
            raise ValueError(f"Empty or duplicate {split} image list")
        self.data_root = data_root

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.from_numpy(load_normalized_image(self.data_root / self.names[index]))

    def fingerprint(self) -> str:
        """Hash selected source contents without caching decoded images or reading test files."""
        digest = hashlib.sha256()
        for name in self.names:
            digest.update(name.encode() + b"\0")
            digest.update(hashlib.sha256((self.data_root / name).read_bytes()).digest())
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
