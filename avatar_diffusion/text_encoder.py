"""Trainable token encoder and spatial cross-attention for the avatar DDPM."""

import torch
from torch import nn

from avatar_diffusion.ddpm import UNet


class TextEncoder(nn.Module):
    """Encode valid tokens with learned positions and two Transformer layers."""

    def __init__(self, vocabulary_size: int, max_length: int, width: int = 64):
        super().__init__()
        self.tokens = nn.Embedding(vocabulary_size, width, padding_idx=0)
        self.positions = nn.Embedding(max_length, width)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(width, 4, width * 4, dropout=0.0,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(2)
        ])
        self.norm = nn.LayerNorm(width)

    def forward(self, ids, valid):
        if ids.ndim != 2 or valid.shape != ids.shape or valid.dtype != torch.bool:
            raise ValueError("Expected token IDs and a matching Boolean validity mask")
        if not valid.any(dim=1).all():
            raise ValueError("Each caption must contain at least one valid token")
        hidden = self.tokens(ids) + self.positions(torch.arange(ids.shape[1], device=ids.device))[None]
        for layer in self.layers:
            hidden = layer(hidden, src_key_padding_mask=~valid)
        return self.norm(hidden).masked_fill(~valid[..., None], 0)


class ConditionalUNet(UNet):
    """Attend from quarter-resolution image features to text tokens encoded from scratch."""

    def __init__(self, vocabulary_size: int, max_length: int, base_channels: int = 32, image_size: int = 32):
        super().__init__(base_channels, image_size)
        self.text_encoder = TextEncoder(vocabulary_size, max_length)
        width = base_channels * 2
        self.query_norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, 4, kdim=64, vdim=64, batch_first=True)

    def encode_text(self, ids, valid):
        """Return token features and mask; cache this pair during reverse sampling."""
        return self.text_encoder(ids, valid), valid

    def condition(self, features, context):
        return self.attend(features, context, self.query_norm, self.cross_attention)

    @staticmethod
    def attend(features, context, query_norm, attention):
        """Add masked token cross-attention to spatial features at their current scale."""
        if context is None:
            raise ValueError("ConditionalUNet requires encoded text")
        tokens, valid = context
        queries = features.flatten(2).transpose(1, 2)
        attended, _ = attention(query_norm(queries), tokens, tokens,
                               key_padding_mask=~valid, need_weights=False)
        return (queries + attended).transpose(1, 2).reshape_as(features)


class DualResolutionConditionalUNet(ConditionalUNet):
    """Attend to text at half and quarter resolution."""

    def __init__(self, vocabulary_size: int, max_length: int, base_channels: int = 32, image_size: int = 32):
        super().__init__(vocabulary_size, max_length, base_channels, image_size)
        width = base_channels * 2
        self.add_module(f"query_norm{self.low_size}", nn.LayerNorm(width))
        self.add_module(f"cross_attention{self.low_size}", nn.MultiheadAttention(width, 4, kdim=64, vdim=64, batch_first=True))

    def apply_block(self, name, features, time, context):
        hidden = super().apply_block(name, features, time, context)
        if name == f"down{self.low_size}":
            return self.attend(hidden, context, getattr(self, f"query_norm{self.low_size}"),
                               getattr(self, f"cross_attention{self.low_size}"))
        return hidden


class MultiScaleConditionalUNet(ConditionalUNet):
    """Modulate high-resolution residual features with pooled text and retain quarter-resolution attention."""

    def __init__(self, vocabulary_size: int, max_length: int, base_channels: int = 32, image_size: int = 32):
        super().__init__(vocabulary_size, max_length, base_channels, image_size)
        c = base_channels
        self.films = nn.ModuleDict({
            f"down{self.high_size}": nn.Linear(64, 2 * c),
            f"down{self.low_size}": nn.Linear(64, 4 * c),
            f"up{self.low_size}": nn.Linear(64, 2 * c),
            f"up{self.high_size}": nn.Linear(64, 2 * c),
        })
        for projection in self.films.values():
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def apply_block(self, name, features, time, context):
        hidden = super().apply_block(name, features, time, context)
        if name == "middle":
            return hidden
        tokens, valid = context
        pooled = (tokens * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        scale, shift = self.films[name](pooled).chunk(2, dim=1)
        return hidden * (1 + scale[:, :, None, None]) + shift[:, :, None, None]


def conditioning_name(kind: str, image_size: int) -> str:
    """Record the actual cross-attention and FiLM feature resolutions."""
    high, low, middle = image_size, image_size // 2, image_size // 4
    return {"attention": f"cross_attention_{middle}x{middle}",
            "attention-dual": f"cross_attention_{low}x{low}_{middle}x{middle}",
            "multiscale-film": f"cross_attention_{middle}x{middle}_film_{low}x{high}"}[kind]
