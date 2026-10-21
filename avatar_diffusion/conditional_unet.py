"""U-Net with text cross-attention at the 8×8 bottleneck."""

from torch import nn

from avatar_diffusion.ddpm import UNet
from avatar_diffusion.text_encoder import TextEncoder


class ConditionalUNet(UNet):
    """Attend from the 8×8 image features to text tokens encoded from scratch."""

    def __init__(
        self, vocabulary_size: int, max_length: int,
        base_channels: int = 32, activation=nn.GELU,
    ):
        super().__init__(base_channels, activation)
        self.text_encoder = TextEncoder(vocabulary_size, max_length)
        width = base_channels * 2
        self.query_norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, 4, kdim=64, vdim=64, batch_first=True)

    def encode_text(self, ids, valid):
        """Encode the caption once, then reuse features and mask at every diffusion step."""
        return self.text_encoder(ids, valid), valid

    def condition(self, features, context):
        """Let each 8×8 image position attend to the valid caption tokens.

        Flatten (B, C, 8, 8) into (B, 64, C) queries, add the attention result,
        then restore the image layout for the decoder.
        Image positions supply queries; text supplies keys and values. PyTorch's
        padding mask uses True for ignored tokens, the opposite of our valid mask.
        """
        tokens, valid = context
        queries = features.flatten(2).transpose(1, 2)
        attended, _ = self.cross_attention(
            self.query_norm(queries), tokens, tokens,
            key_padding_mask=~valid, need_weights=False,
        )
        conditioned = queries + attended
        return conditioned.transpose(1, 2).reshape_as(features)
