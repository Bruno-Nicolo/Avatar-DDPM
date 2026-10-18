"""Explicit weight-only initialization for a new training phase, distinct from resume."""
import hashlib
from pathlib import Path
import torch


def initialize_model(model, path, expected_sha256, config, train_names, validation_names):
    """Verify parent identity, forward sources and data; leave optimizer, cursors and RNG fresh."""
    actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_sha != expected_sha256:
        raise ValueError('Initialization parent SHA256 differs from the declared checkpoint')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('format_version') != 3:
        raise ValueError('Initialization requires a version3 parent checkpoint')
    parent = saved['config']
    for field in ('architecture','base_channels','timesteps','schedule','image_size','coordinate_channels',
                  'text','manifest_sha256','train_source_sha256','validation_source_sha256','preprocessing'):
        if parent.get(field) != config.get(field):
            raise ValueError('Initialization architecture, vocabulary or training data differs: ' + field)
    for name in ('ddpm.py','conditional_unet.py','text_encoder.py','data.py','dataset.py','captions.py','attribute_labels.py'):
        if parent['source_sha256'][name] != config['source_sha256'][name]:
            raise ValueError('Initialization forward/data source differs: ' + name)
    if saved['training_images'] != train_names or saved['validation_images'] != validation_names:
        raise ValueError('Initialization train/validation identities differ')
    model.load_state_dict(saved['model'], strict=True)
    return {'policy':'model weights only; fresh optimizer, sampler and RNG', 'parent_sha256':actual_sha,
            'parent_step':saved['step'], 'parent_examples_seen':saved['examples_seen'],
            'parent_config':parent}
