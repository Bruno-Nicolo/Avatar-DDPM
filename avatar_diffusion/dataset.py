"""Load train/validation images and optional caption tokens from a manifest."""

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from avatar_diffusion.data import IMAGE_SIZE, load_normalized_image, read_attributes
from avatar_diffusion.captions import caption_from_attributes


class AvatarDataset(Dataset):
    """Keep normalized images in RAM, with optional caption tokens and padding masks."""

    def __init__(self, manifest_path: Path, data_root: Path, split: str, limit: int | None = None, vocabulary=None,
                 selection: list[str] | None = None):
        if split not in ("train", "validation"):
            raise ValueError("Training tools may only read train and validation splits")

        manifest = json.loads(manifest_path.read_text())
        if manifest["preprocessing"]["image_size"] != IMAGE_SIZE:
            raise ValueError("Expected a 32×32 manifest")

        # Sort before selecting a subset so the same limit always picks the same images.
        self.names = sorted(row["image"] for row in manifest["records"] if row["split"] == split)

        if selection is not None:
            if split != "train" or limit is not None:
                raise ValueError("An explicit selection requires train split and no image limit")

            selected_names = set(selection)
            if not selection or len(selection) != len(selected_names) or not selected_names <= set(self.names):
                raise ValueError("Selection must contain distinct train images only")
            self.names = sorted(selection)

        if limit is not None:
            if limit < 1 or limit > len(self.names):
                raise ValueError(f"Invalid image limit for {split}: {limit}")
            self.names = self.names[:limit]

        if not self.names or len(self.names) != len(set(self.names)):
            raise ValueError(f"Empty or duplicate {split} image list")

        # Decode and normalize once; every epoch reuses the same tensors in RAM.
        self.images = torch.stack([
            torch.from_numpy(load_normalized_image(data_root / name))
            for name in self.names
        ])

        self.captions = None
        self.encoded = None
        if vocabulary is not None:
            # Captions and tokens are fixed: prepare them once instead of at every epoch.
            self.captions = [caption_from_attributes(read_attributes((data_root / name).with_suffix(".csv")))
                             for name in self.names]

            self.encoded = [tuple(torch.from_numpy(value) for value in vocabulary.encode(caption))
                            for caption in self.captions]

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image = self.images[index]

        if self.encoded is None:
            return image

        ids, valid = self.encoded[index]
        return image, ids, valid
