"""Encode caption tokens with a Transformer trained from scratch."""

import torch
from torch import nn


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
        """Encode (B, L) IDs as (B, L, width) features; valid is false for padding.

        Token and position embeddings are summed before self-attention. Padding
        is excluded from attention keys and its output vectors are set to zero.
        There is no causal mask: each word can attend to the whole caption.
        """
        positions = torch.arange(ids.shape[1], device=ids.device)
        hidden = self.tokens(ids) + self.positions(positions)[None]
        for layer in self.layers:
            hidden = layer(hidden, src_key_padding_mask=~valid)
        return self.norm(hidden).masked_fill(~valid[..., None], 0)
