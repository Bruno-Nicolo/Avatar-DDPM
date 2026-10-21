"""Semantic attribute classifiers and cross-entropy on reconstructed DDPM images."""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS


ARCHITECTURE = "spatial8_batchnorm_independent_heads_gelu_dropout"
FIELDS = ("face_color", "face_shape", "hair", "hair_color", "facial_hair", "glasses")
LABELS = {field: tuple(dict.fromkeys(ATTRIBUTE_LABELS[field])) for field in FIELDS}
CLASS_IDS = {field: tuple(LABELS[field].index(label) for label in ATTRIBUTE_LABELS[field]) for field in FIELDS}
COARSE_LABELS = {"hair": ("absent", "short", "long", "other"),
                 "facial_hair": ("absent", "present"), "glasses": ("absent", "present")}


def _coarse_id(field, label):
    if field == "hair":
        category = ("absent" if label == "a bald head" else "long" if label.startswith("long ")
                    else "short" if label.startswith("short ") or label in ("a close buzz cut", "a receding hairline")
                    else "other")
    else:
        absent = "no facial hair" if field == "facial_hair" else "no glasses"
        category = "absent" if label == absent else "present"
    return COARSE_LABELS[field].index(category)


COARSE_CLASS_IDS = {field: tuple(_coarse_id(field, label) for label in LABELS[field]) for field in COARSE_LABELS}


def semantic_targets(attributes):
    """Merge artwork variants described identically; ignore invisible bald-hair color."""
    return [(-1 if field == "hair_color" and attributes["hair"] == 0 else CLASS_IDS[field][attributes[field]])
            for field in FIELDS]


class SemanticProbe(nn.Module):
    """Predict the six caption attributes from 32×32 RGB images using GELU."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.AvgPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.AvgPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.Flatten(),
        )
        self.heads = nn.ModuleDict({field: nn.Sequential(
            nn.Linear(64 * 8 * 8, 64), nn.GELU(), nn.Dropout(.2), nn.Linear(64, len(LABELS[field])))
            for field in FIELDS})

    def forward(self, images):
        features = self.features(images)
        return {field: layer(features) for field, layer in self.heads.items()}


def load_teacher(path: Path, device, weights: dict):
    """Freeze the training teacher and reject unqualified or mislabelled heads."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved.get("role") != "semantic_training_teacher" or saved["labels"] != LABELS
            or saved.get("architecture") != ARCHITECTURE):
        raise ValueError("Expected the separate semantic training teacher with this caption schema")
    if not weights or any(field not in saved["eligible"] or not saved["eligible"][field]
                          or not math.isfinite(weight) or weight <= 0 for field, weight in weights.items()):
        raise ValueError("Every weighted head must pass the frozen teacher eligibility gate")
    model = SemanticProbe().to(device)
    model.load_state_dict(saved["model"])
    return model.eval().requires_grad_(False), saved


def semantic_cross_entropy(logits, targets, field, coarse=None):
    """Use fine labels for specific requests and grouped CE for generic visible constraints."""
    actual = targets[:, FIELDS.index(field)]
    ce = F.cross_entropy(logits, actual, ignore_index=-1, reduction="none")
    if coarse is not None and field in coarse:
        if field not in COARSE_LABELS or ((coarse[field] >= 0) & (actual >= 0)).any():
            raise ValueError("A coarse constraint requires an omitted fine label in the same row")
        mapping = COARSE_CLASS_IDS[field]
        # Summing exp(logits) within each group makes softmax sum its fine-class probabilities.
        grouped = torch.stack([torch.logsumexp(logits[:, [i for i, value in enumerate(mapping) if value == category]], dim=1)
                               for category in range(len(COARSE_LABELS[field]))], dim=1)
        ce = ce + F.cross_entropy(grouped, coarse[field], ignore_index=-1, reduction="none")
    return ce


def conditioning_loss(model, teacher, clean, timesteps, noise, context, targets, weights, coarse=None, alpha_floor=0.):
    """Return noise MSE and CE weighted by max(alpha_bar_t, the declared floor)."""
    noisy = model.noisy_image(clean, timesteps, noise)
    prediction = model.predict(noisy, timesteps, context)
    alpha = model.cumulative_alphas[timesteps, None, None, None]
    reconstructed = (noisy - (1 - alpha).sqrt() * prediction) / alpha.sqrt()
    # Keep autograd through the frozen teacher: its image gradients train the denoiser.
    logits = teacher(reconstructed.clamp(-1, 1))
    components = {}
    for field in weights:
        ce = semantic_cross_entropy(logits[field], targets, field, coarse)
        # Keep the full batch denominator: absent attributes provide no supervision.
        components[field] = (alpha.flatten().clamp_min(alpha_floor) * ce).mean()
    return F.mse_loss(prediction, noise), components
