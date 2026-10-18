"""Color cross-entropy through a frozen teacher, in addition to DDPM noise MSE."""

from pathlib import Path

import torch
from torch.nn import functional as F

from avatar_diffusion.attribute_probe import AttributeProbe


def load_teacher(path: Path, device):
    """Freeze weights and BatchNorm statistics while retaining gradients to image pixels."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("role") != "color_training_teacher" or saved.get("activation") != "gelu":
        raise ValueError("Expected a separate GELU color training teacher, not the evaluation judge")
    if saved["validation_color_accuracy"] < 0.90:
        raise ValueError("Color teacher failed its predeclared 90% validation accuracy gate")
    model = AttributeProbe().to(device)
    model.load_state_dict(saved["model"])
    return model.eval().requires_grad_(False)


def conditioning_loss(model, teacher, clean, timesteps, noise, context, targets):
    """Weight CE by alpha-bar to attenuate unreliable high-noise reconstructions."""
    noisy = model.noisy_image(clean, timesteps, noise)
    prediction = model.predict(noisy, timesteps, context)
    mse = F.mse_loss(prediction, noise)
    alpha = model.cumulative_alphas[timesteps, None, None, None]
    reconstructed = (noisy - (1 - alpha).sqrt() * prediction) / alpha.sqrt()
    color_logits, _ = teacher(reconstructed.clamp(-1, 1))
    ce = F.cross_entropy(color_logits, targets, reduction="none")
    return mse, (alpha.flatten() * ce).mean()
