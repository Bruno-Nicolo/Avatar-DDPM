"""Training-only partial captions; inference always receives the exact requested text."""

import torch
from avatar_diffusion.attribute_conditioning import FIELDS, semantic_targets
from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.captions import caption_from_attributes
from avatar_diffusion.data import ATTRIBUTE_VARIANTS

CAPTION_POLICIES = {'partial': 'half_complete_half_partial_semantic_aliases',
                    'covered': 'half_complete_complementary_triplets_independent_alias_cycle'}


def training_example(attributes, included, hair_alias, beard_alias):
    """Return a faithful short caption, fine labels and optional beard-presence constraint."""
    if not included or set(included) - set(FIELDS):
        raise ValueError('Short captions require known semantic attributes')
    targets = [-1] * len(FIELDS)
    presence = {'facial_hair': -1}
    parts = []
    actual = semantic_targets(attributes)
    for field in ATTRIBUTE_VARIANTS:
        if field not in included:
            continue
        phrase = ATTRIBUTE_LABELS[field][attributes[field]]
        targets[FIELDS.index(field)] = actual[FIELDS.index(field)]
        if beard_alias and field == 'facial_hair' and phrase != 'no facial hair':
            phrase = 'with facial hair'
            targets[FIELDS.index(field)] = -1
            presence[field] = 1
        if hair_alias and field == 'hair' and phrase == 'long tight curls':
            phrase = 'long curly hair'
        parts.append(phrase)
    # The introductory "with" already supplies the first clause's preposition.
    if parts[0].startswith('with '):
        parts[0] = parts[0][5:]
    return 'a cartoon avatar with ' + ', '.join(parts) + '.', targets, presence


def augment_batch(batch, vocabulary, attributes_by_ids, seed, step, *, covered=False, batches_per_epoch=None):
    """Sample partial captions or cover complementary triplets and all four alias mixes."""
    if covered and (batches_per_epoch is None or batches_per_epoch < 1):
        raise ValueError('Covered captions require the actual number of batches per epoch')
    pixels, ids, mask = batch
    rng = torch.Generator().manual_seed(seed + 300000 + step)
    encoded, targets, presence = [], [], []
    for original_ids in ids:
        attributes = attributes_by_ids[tuple(original_ids.tolist())]
        epoch = step // batches_per_epoch if covered else None
        complete = ((epoch + int(original_ids.sum())) % 2 == 0 if covered
                    else torch.rand((), generator=rng).item() < .5)
        if complete:
            text = caption_from_attributes(attributes)
            actual = semantic_targets(attributes)
            coarse = {'facial_hair': -1}
        else:
            if covered:
                visit = epoch // 2
                included = (['face_shape', 'facial_hair', 'hair'] if visit % 2 == 0
                            else ['face_color', 'hair_color', 'glasses'])
                included = [field for field in included if semantic_targets(attributes)[FIELDS.index(field)] >= 0]
                mix = (visit // 2) % 4
                hair_alias, beard_alias = bool(mix & 1), bool(mix & 2)
            else:
                visible = [field for field, value in zip(FIELDS, semantic_targets(attributes)) if value >= 0]
                count = int(torch.randint(1, len(visible) + 1, (), generator=rng))
                included = [visible[i] for i in torch.randperm(len(visible), generator=rng)[:count].tolist()]
                hair_alias = beard_alias = torch.rand((), generator=rng).item() < .5
            text, actual, coarse = training_example(attributes, included, hair_alias, beard_alias)
        pair = vocabulary.encode(text)
        if vocabulary.token_to_id['<unk>'] in pair[0]:
            raise ValueError('Training aliases must use the freshly regenerated train-only vocabulary')
        encoded.append(pair)
        targets.append(actual)
        presence.append(coarse['facial_hair'])
    new_ids = torch.stack([torch.from_numpy(pair[0]) for pair in encoded])
    new_mask = torch.stack([torch.from_numpy(pair[1]) for pair in encoded])
    return (pixels, new_ids, new_mask), torch.tensor(targets), {'facial_hair': torch.tensor(presence)}
