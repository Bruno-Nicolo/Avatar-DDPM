"""Audit training-only availability of single-attribute image pairs."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from avatar_diffusion.data import ATTRIBUTE_VARIANTS, read_attributes


def find_pairs(records, field, ignore_absent_glasses_color=False):
    """Require equal other attributes; optionally ignore only an absent accessory's color."""
    if field not in ('face_color', 'face_shape'):
        raise ValueError('Expected face_color or face_shape')
    names = [r['image'] for r in records]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate image IDs')
    groups = defaultdict(list)
    for record in sorted(records, key=lambda r: r['image']):
        attributes = record['attributes']
        if attributes.keys() != ATTRIBUTE_VARIANTS.keys():
            raise ValueError('Expected all 18 attributes')
        key = tuple((k, attributes[k]) for k in ATTRIBUTE_VARIANTS if k != field
                    and not (ignore_absent_glasses_color and k == 'glasses_color'
                             and attributes['glasses'] == 11))
        groups[key].append(record)
    return sorted([a['image'], b['image']]
                  for group in groups.values() for i, a in enumerate(group)
                  for b in group[i+1:] if a['attributes'][field] != b['attributes'][field])


def audit(manifest_path, data_root):
    """Read CSVs only for train IDs; bind results to the manifest and metadata bytes."""
    manifest = json.loads(manifest_path.read_text())
    names = sorted(r['image'] for r in manifest['records'] if r['split'] == 'train')
    if not names or len(names) != len(set(names)):
        raise ValueError('Expected distinct training IDs')
    records = []
    fingerprint = hashlib.sha256()
    for name in names:
        metadata = (data_root/name).with_suffix('.csv')
        fingerprint.update(name.encode())
        fingerprint.update(hashlib.sha256(metadata.read_bytes()).digest())
        records.append({'image': name, 'attributes': read_attributes(metadata)})
    fields = {}
    for field in ('face_color', 'face_shape'):
        exact = find_pairs(records, field)
        visible = find_pairs(records, field, ignore_absent_glasses_color=True)
        fields[field] = {'exact_pairs': exact, 'exact_pair_count': len(exact),
                         'absent_glasses_color_ignored_pairs': visible,
                         'absent_glasses_color_ignored_pair_count': len(visible)}
    return {'train_count': len(names), 'training_images': names,
            'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            'training_metadata_sha256': fingerprint.hexdigest(), 'fields': fields,
            'exact_pair_training_available': all(f['exact_pair_count'] > 0 for f in fields.values()),
            'scope': 'Train CSVs only; no validation/test/OOD image or CSV read',
            'limitation': 'Equal metadata are a necessary condition, not pixel-level verification of a counterfactual pair',
            'prompt_changes': False, 'production_changes': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('data/prepared/manifest.json'))
    parser.add_argument('--data-root', type=Path, default=Path('data/raw/cartoonset10k'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Use a new report path')
    result = audit(args.manifest, args.data_root)
    result['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'training_images'}, indent=2))


if __name__ == '__main__':
    main()
