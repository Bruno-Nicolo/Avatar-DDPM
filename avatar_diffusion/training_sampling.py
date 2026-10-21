"""Compute image weights for optional balanced sampling with PyTorch."""

import torch


def conditioning_sampling_weights(targets):
    """Give equal probability to each observed shape/hair/beard-presence training cell."""
    from avatar_diffusion.attribute_conditioning import FIELDS, LABELS
    selected = targets[:, [FIELDS.index(f) for f in ('face_shape', 'hair', 'facial_hair')]]
    if len(selected) == 0 or (selected < 0).any():
        raise ValueError('Balanced sampling requires complete selected training labels')
    keys = torch.stack((selected[:, 0], selected[:, 1],
        (selected[:, 2] != LABELS['facial_hair'].index('no facial hair')).long()), dim=1)
    cells, inverse, counts = torch.unique(keys, dim=0, return_inverse=True, return_counts=True)
    # Each image gets 1 / cell size, so every observed cell has the same total weight.
    weights = counts.double().reciprocal()[inverse]
    metadata = {'policy': 'uniform_observed_shape_hair_beard_presence_cells',
        'fields': ['face_shape', 'hair', 'facial_hair_presence'], 'replacement': True,
        'draws_per_cycle': len(targets), 'cell_counts': torch.cat((cells, counts[:, None]), dim=1).tolist()}
    return weights, metadata
