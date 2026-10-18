"""Trainable token encoder and spatial cross-attention for the avatar DDPM."""

import torch
from torch import nn


class TextEncoder(nn.Module):
    """Encode valid tokens with learned positions and two Transformer layers."""

    def __init__(self, vocabulary_size: int, max_length: int, width: int = 64):
        super().__init__()
        # Embeddings map token IDs to trainable vectors; ID 0 is reserved for padding.
        self.tokens = nn.Embedding(vocabulary_size, width, padding_idx=0)
        # Position vectors let the Transformer distinguish token order.
        self.positions = nn.Embedding(max_length, width)
        # Self-attention lets each token representation use context from other tokens.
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
        positions = torch.arange(ids.shape[1], device=ids.device)
        # Sum token meaning and position so the model receives both.
        hidden = self.tokens(ids) + self.positions(positions)[None]
        for layer in self.layers:
            # The mask prevents padded positions from acting as keys in attention.
            hidden = layer(hidden, src_key_padding_mask=~valid)
        # Normalize the representations and keep padding out of downstream computation.
        return self.norm(hidden).masked_fill(~valid[..., None], 0)
