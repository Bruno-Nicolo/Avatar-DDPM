"""Check image attributes and use their errors to train the generator."""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS


ARCHITECTURE = "spatial8_batchnorm_independent_heads_gelu_dropout"
FIELDS = ("face_color", "face_shape", "hair", "hair_color", "facial_hair", "glasses")
# Drawings with the same description share one class.
LABELS = {field: tuple(dict.fromkeys(ATTRIBUTE_LABELS[field])) for field in FIELDS}
CLASS_IDS = {field: tuple(LABELS[field].index(label) for label in ATTRIBUTE_LABELS[field]) for field in FIELDS}
COARSE_LABELS = {"hair": ("absent", "short", "long", "other"),
                 "facial_hair": ("absent", "present"), "glasses": ("absent", "present")}


def _coarse_id(field, label):
    """Map a detailed label to a simple group, such as short or long hair."""
    if field == "hair":
        if label == "a bald head":
            category = "absent"
        elif label.startswith("long "):
            category = "long"
        elif label.startswith("short ") or label in ("a close buzz cut", "a receding hairline"):
            category = "short"
        else:
            category = "other"
    else:
        absent = "no facial hair" if field == "facial_hair" else "no glasses"
        category = "absent" if label == absent else "present"
    return COARSE_LABELS[field].index(category)


COARSE_CLASS_IDS = {field: tuple(_coarse_id(field, label) for label in LABELS[field]) for field in COARSE_LABELS}


def semantic_targets(attributes):
    """Return the class to learn for each attribute; -1 means ignore it."""
    targets = [CLASS_IDS[field][attributes[field]] for field in FIELDS]
    # Hair color cannot be checked on a bald head.
    if attributes["hair"] == 0:
        targets[FIELDS.index("hair_color")] = -1
    return targets


class SemanticProbe(nn.Module):
    """Predict six attributes from an avatar image."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.AvgPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.AvgPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.Flatten(),
        )
        # Each attribute has its own classifier, using the same image features.
        self.heads = nn.ModuleDict({field: nn.Sequential(
            nn.Linear(64 * 8 * 8, 64), nn.GELU(), nn.Dropout(.2), nn.Linear(64, len(LABELS[field])))
            for field in FIELDS})

    def forward(self, images):
        features = self.features(images)
        return {field: layer(features) for field, layer in self.heads.items()}


def load_teacher(path: Path, device, weights: dict):
    """Load a checked teacher and freeze its weights."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved.get("role") != "semantic_training_teacher" or saved["labels"] != LABELS
            or saved.get("architecture") != ARCHITECTURE):
        raise ValueError("Expected the separate semantic training teacher with this caption schema")
    if not weights:
        raise ValueError("Select at least one teacher attribute")
    for field, weight in weights.items():
        if not saved["eligible"].get(field, False) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("Each selected attribute needs a qualified head and a positive weight")

    model = SemanticProbe().to(device)
    model.load_state_dict(saved["model"])
    return model.eval().requires_grad_(False), saved


def semantic_cross_entropy(logits, targets, field, coarse=None):
    """Compare predictions with detailed labels or simple groups."""
    actual = targets[:, FIELDS.index(field)]
    error = F.cross_entropy(logits, actual, ignore_index=-1, reduction="none")
    if coarse is None or field not in coarse:
        return error

    grouped_targets = coarse[field]
    if field not in COARSE_LABELS or ((grouped_targets >= 0) & (actual >= 0)).any():
        raise ValueError("A grouped target must replace the detailed label in the same row")

    # Combine detailed classes into groups, such as short hair.
    mapping = COARSE_CLASS_IDS[field]
    groups = []
    for category in range(len(COARSE_LABELS[field])):
        members = [index for index, group in enumerate(mapping) if group == category]
        groups.append(torch.logsumexp(logits[:, members], dim=1))
    grouped_logits = torch.stack(groups, dim=1)
    return error + F.cross_entropy(grouped_logits, grouped_targets, ignore_index=-1, reduction="none")


def conditioning_loss(model, teacher, clean, timesteps, noise, context, targets, weights, coarse=None, alpha_floor=0.):
    """Return noise prediction error and the error for each selected attribute."""
    noisy = model.noisy_image(clean, timesteps, noise)
    prediction = model.denoiser(noisy, timesteps, context)
    alpha = model.cumulative_alphas[timesteps, None, None, None]
    # Estimate the clean image so the teacher can check its attributes.
    reconstructed = (noisy - (1 - alpha).sqrt() * prediction) / alpha.sqrt()
    # The teacher stays frozen, but its image gradients train the generator.
    logits = teacher(reconstructed.clamp(-1, 1))
    # Give less weight to checks made from very noisy images.
    step_weights = alpha.flatten().clamp_min(alpha_floor)
    components = {}
    for field in weights:
        ce = semantic_cross_entropy(logits[field], targets, field, coarse)
        # Missing labels add zero error to the batch average.
        components[field] = (step_weights * ce).mean()
    return F.mse_loss(prediction, noise), components
