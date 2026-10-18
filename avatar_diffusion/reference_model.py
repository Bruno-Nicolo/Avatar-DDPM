"""Explicit SiLU reference for the evaluated demo and historical evidence.

New training uses the GELU models. These classes only reconstruct the architecture
that produced the saved reference checkpoints; they never reinterpret old weights.
"""

from torch import nn

from avatar_diffusion.ddpm import UNet
from avatar_diffusion.conditional_unet import ConditionalUNet
from avatar_diffusion.attribute_probe import AttributeProbe


class ReferenceUNet(UNet):
    def __init__(self, base_channels=32):
        super().__init__(base_channels, activation=nn.SiLU)


class ReferenceConditionalUNet(ConditionalUNet):
    def __init__(self, vocabulary_size, max_length, base_channels=32):
        super().__init__(vocabulary_size, max_length, base_channels, activation=nn.SiLU)


class ReferenceAttributeProbe(AttributeProbe):
    def __init__(self):
        super().__init__(activation=nn.SiLU)
