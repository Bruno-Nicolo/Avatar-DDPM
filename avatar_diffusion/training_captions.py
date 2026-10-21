"""Training-only partial captions; inference always receives the exact requested text."""

import torch
from avatar_diffusion.attribute_conditioning import FIELDS, semantic_targets, COARSE_LABELS, COARSE_CLASS_IDS
from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.captions import caption_from_attributes
from avatar_diffusion.data import ATTRIBUTE_VARIANTS

CAPTION_POLICIES = {'partial': 'half_complete_half_partial_semantic_aliases',
                    'covered': 'half_complete_complementary_triplets_independent_alias_cycle',
                    'practical': 'half_complete_variable_subset_generic_constraints_random_order'}


def training_example(attributes, included, hair_alias, beard_alias):
    """Return a faithful short caption, fine labels and optional beard-presence constraint.

    A target of -1 omits supervision: an unmentioned attribute is not a negative label.
    """
    if not included or set(included) - set(FIELDS):
        raise ValueError('Short captions require known semantic attributes')
    targets = [-1] * len(FIELDS)
    presence = {field: -1 for field in COARSE_LABELS}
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


def practical_example(attributes, included):
    """Describe only requested visible attributes; generic words carry coarse targets."""
    if not included or len(included) != len(set(included)) or set(included) - set(FIELDS):
        raise ValueError('Practical captions require distinct known fields')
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
                phrase = ('with facial hair' if field == 'facial_hair' else 'with glasses') if category == 'present' else phrase
                targets[index] = -1
                coarse[field] = group
            elif category in ('short', 'long'):
                phrase = category + ' hair'
                targets[index] = -1
                coarse[field] = group
            # Bald and ambiguous lengths keep their existing fine labels and captions.
        parts.append(phrase)
    if not parts:
        raise ValueError('Practical caption has no visible constraint')
    if parts[0].startswith('with '):
        parts[0] = parts[0][5:]
    return 'a cartoon avatar with ' + ', '.join(parts) + '.', targets, coarse


def augment_batch(batch, vocabulary, attributes_by_ids, seed, step, *, policy='partial', batches_per_epoch=None):
    """Generate step-local faithful training text without altering pixels or inference."""
    if policy not in CAPTION_POLICIES:
        raise ValueError('Unknown training caption policy')
    scheduled = policy in ('covered', 'practical')
    if scheduled and (batches_per_epoch is None or batches_per_epoch < 1):
        raise ValueError('Scheduled captions require the actual number of batches per epoch')
    pixels, ids, mask = batch
    rng = torch.Generator().manual_seed(seed + 300000 + step)
    encoded, targets, coarse_rows = [], [], []
    for original_ids in ids:
        attributes = attributes_by_ids[tuple(original_ids.tolist())]
        epoch = step // batches_per_epoch if scheduled else None
        complete = ((epoch + int(original_ids.sum())) % 2 == 0 if scheduled
                    else torch.rand((), generator=rng).item() < .5)
        if complete:
            text = caption_from_attributes(attributes)
            actual = semantic_targets(attributes)
            coarse = {field: -1 for field in COARSE_LABELS}
        elif policy == 'practical':
            visible = [field for field, value in zip(FIELDS, semantic_targets(attributes)) if value >= 0]
            # Four-attribute requests are withheld for the new confirmation panel.
            counts = [count for count in (1, 2, 3, 5, 6) if count <= len(visible)]
            count = counts[int(torch.randint(len(counts), (), generator=rng))]
            included = [visible[i] for i in torch.randperm(len(visible), generator=rng)[:count].tolist()]
            text, actual, coarse = practical_example(attributes, included)
        else:
            if policy == 'covered':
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
        coarse_rows.append(coarse)
    new_ids = torch.stack([torch.from_numpy(pair[0]) for pair in encoded])
    new_mask = torch.stack([torch.from_numpy(pair[1]) for pair in encoded])
    return ((pixels, new_ids, new_mask), torch.tensor(targets),
            {field: torch.tensor([row[field] for row in coarse_rows]) for field in COARSE_LABELS})
