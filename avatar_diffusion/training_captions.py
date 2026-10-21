"""Create shorter captions for training. Inference keeps the requested text."""

import torch

from avatar_diffusion.attribute_conditioning import FIELDS, semantic_targets, COARSE_LABELS, COARSE_CLASS_IDS
from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.captions import caption_from_attributes


def practical_example(attributes, included):
    """Build a short caption and labels for the attributes it mentions."""
    if not included or len(included) != len(set(included)) or set(included) - set(FIELDS):
        raise ValueError('Practical captions require distinct known fields')

    # Ignore attributes that the caption does not mention.
    targets = [-1] * len(FIELDS)
    coarse = {field: -1 for field in COARSE_LABELS}
    actual = semantic_targets(attributes)
    parts = []

    for field in included:
        index = FIELDS.index(field)
        if actual[index] < 0:
            continue
        phrase = ATTRIBUTE_LABELS[field][attributes[field]]
        targets[index] = actual[index]
        if field in COARSE_LABELS:
            group = COARSE_CLASS_IDS[field][actual[index]]
            category = COARSE_LABELS[field][group]
            if field in ('facial_hair', 'glasses'):
                if category == 'present':
                    phrase = 'with facial hair' if field == 'facial_hair' else 'with glasses'
                targets[index] = -1
                coarse[field] = group
            elif category in ('short', 'long'):
                phrase = category + ' hair'
                targets[index] = -1
                coarse[field] = group
            # Keep the detailed label for bald or unclear hair lengths.
        parts.append(phrase)

    if not parts:
        raise ValueError('Practical caption has no visible constraint')

    # The opening phrase already supplies the first 'with'.
    if parts[0].startswith('with '):
        parts[0] = parts[0][5:]
    return 'a cartoon avatar with ' + ', '.join(parts) + '.', targets, coarse


def augment_batch(batch, vocabulary, attributes_by_ids, seed, step, *, batches_per_epoch):
    """Mix complete and short captions without changing the images."""
    if batches_per_epoch < 1:
        raise ValueError("batches_per_epoch must be positive")

    pixels, ids, _ = batch
    rng = torch.Generator().manual_seed(seed + 300000 + step)
    epoch = step // batches_per_epoch
    unknown_id = vocabulary.token_to_id["<unk>"]
    encoded, targets, coarse_rows = [], [], []

    for original_ids in ids:
        attributes = attributes_by_ids[tuple(original_ids.tolist())]
        actual = semantic_targets(attributes)
        # Each image alternates between complete and short captions across epochs.
        complete = (epoch + int(original_ids.sum())) % 2 == 0
        if complete:
            text = caption_from_attributes(attributes)
            coarse = {field: -1 for field in COARSE_LABELS}
        else:
            visible = [field for field, value in zip(FIELDS, actual) if value >= 0]
            # Keep four-attribute requests out of training, as in the original recipe.
            counts = [count for count in (1, 2, 3, 5, 6) if count <= len(visible)]
            count = counts[int(torch.randint(len(counts), (), generator=rng))]
            included = [visible[i] for i in torch.randperm(len(visible), generator=rng)[:count].tolist()]
            text, actual, coarse = practical_example(attributes, included)

        pair = vocabulary.encode(text)
        if unknown_id in pair[0]:
            raise ValueError('Regenerate the train-only vocabulary before training with these captions')
        encoded.append(pair)
        targets.append(actual)
        coarse_rows.append(coarse)

    # Replace caption tokens and labels together, keeping the original pixels.
    new_ids = torch.stack([torch.from_numpy(pair[0]) for pair in encoded])
    new_mask = torch.stack([torch.from_numpy(pair[1]) for pair in encoded])
    return ((pixels, new_ids, new_mask), torch.tensor(targets),
            {field: torch.tensor([row[field] for row in coarse_rows]) for field in COARSE_LABELS})
