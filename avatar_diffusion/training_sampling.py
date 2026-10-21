"""Training-only cell balancing; image decoding remains in the frozen dataset module."""

import hashlib
import torch
from torch.utils.data import WeightedRandomSampler
from avatar_diffusion.dataset import EpochBatchSampler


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
        'draws_per_cycle': len(targets), 'cell_counts': torch.cat((cells, counts[:, None]), dim=1).tolist(),
        'weights_sha256': hashlib.sha256(weights.numpy().tobytes()).hexdigest()}
    return weights, metadata



class CellBalancedBatchSampler(EpochBatchSampler):
    """Replay replacement draws from fixed training weights with a verified cursor."""

    def __init__(self, size, batch_size, seed, weights):
        super().__init__(size, batch_size, seed)
        self.weights = torch.as_tensor(weights, dtype=torch.float64).detach().cpu().clone()
        if (self.weights.shape != (size,) or not torch.isfinite(self.weights).all()
                or not (self.weights > 0).all()):
            raise ValueError('Sampling weights must be finite positive values for every selected image')
        self.weights_sha256 = hashlib.sha256(self.weights.numpy().tobytes()).hexdigest()

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = list(WeightedRandomSampler(self.weights, self.size, replacement=True, generator=generator))
        for offset in range(self.next_batch * self.batch_size, self.size, self.batch_size):
            yield order[offset:offset + self.batch_size]

    def state_dict(self):
        return {**super().state_dict(), 'weights_sha256': self.weights_sha256}

    def load_state_dict(self, state):
        if state.get('weights_sha256') != self.weights_sha256:
            raise ValueError('Sampler distribution differs from the saved cursor')
        super().load_state_dict(state)
