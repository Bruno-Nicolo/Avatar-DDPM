"""Choose how often each training image is sampled."""

import torch

from avatar_diffusion.attribute_conditioning import FIELDS, LABELS


def conditioning_sampling_weights(targets):
    """Give equal total weight to each observed shape, hair and beard group."""
    fields = ('face_shape', 'hair', 'facial_hair')
    selected = targets[:, [FIELDS.index(field) for field in fields]]
    if len(selected) == 0 or (selected < 0).any():
        raise ValueError('Balanced sampling requires complete selected training labels')
    # Group beard styles by presence, while keeping shape and hair classes.
    beard_present = (selected[:, 2] != LABELS['facial_hair'].index('no facial hair')).long()
    keys = torch.stack((selected[:, 0], selected[:, 1], beard_present), dim=1)
    cells, inverse, counts = torch.unique(keys, dim=0, return_inverse=True, return_counts=True)
    # Images from smaller groups get more weight.
    weights = counts.double().reciprocal()[inverse]
    metadata = {'policy': 'uniform_observed_shape_hair_beard_presence_cells',
        'fields': ['face_shape', 'hair', 'facial_hair_presence'], 'replacement': True,
        'draws_per_cycle': len(targets), 'cell_counts': torch.cat((cells, counts[:, None]), dim=1).tolist()}
    return weights, metadata
