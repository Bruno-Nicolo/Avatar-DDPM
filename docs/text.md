# Captions and tokenizer (module 2)

Run [data preparation](data.md) once to write both `data/prepared/manifest.json` and `data/prepared/vocab.json`:

```sh
.venv/bin/python -m avatar_diffusion.prepare_data
```

## Caption contract

`caption_from_attributes` visits the 18 documented attributes in one fixed order and uses the visual phrases in `attribute_labels.py`. A caption can say `a cartoon avatar with a long chin, outward angled eyes, visible eyelashes, ...`. Captions contain no numeric variant indices. The phrases were checked against training images; Google publishes only indices, so these descriptions are approximate project annotations rather than official variant names. Similar artwork variants, especially hairstyles, may share one phrase. The `face_color` and `face_shape` phrases remain distinct for every value so the held-out combinations remain distinct in text.

Captions are generated from the source CSV attributes when needed. There is no caption cache to maintain: the same record always produces the same text.

## Vocabulary contract

The tokenizer lowercases text and separates words, commas, and periods. It uses four special tokens: `<pad>`, `<unk>`, `<bos>`, and `<eos>`. `Vocabulary.from_training_captions` receives **only** records whose split is `train`; token frequencies determine a deterministic token order, and the longest training caption determines the padded length. `Vocabulary.encode` returns integer IDs and a Boolean attention mask. Unknown words map to `<unk>`; overlong prompts raise an error instead of being silently truncated.

For the current split, 7,757 training captions produce 135 vocabulary entries and a padded length of 79 tokens including start and end markers. The split construction checks that every observed individual attribute value appears in training. Validation and test captions are never used to fit the vocabulary.

`prepare_data` computes the split once, saves the manifest, and fits `data/prepared/vocab.json` from training records in the same run. The text encoder will load its token IDs and padded length from this file.

The [conditional model](conditional.md) converts the ID and mask arrays into tensors for a two-layer Transformer trained from scratch. Its token representations feed cross-attention in the U-Net. Words used in the captions, including `blue`, have a learned token, but a free-form prompt is still outside the structured caption format used for training. A glasses-color phrase may describe metadata that is not visible when an avatar has no glasses.

## Verification

```sh
.venv/bin/python -m unittest discover -s tests -v
```

The text tests check label coverage, numeric-free captions, distinct OOD attribute phrases, stable caption order, padding, and a validation-only color word that must stay outside the vocabulary.

The [focused conditioning pilot](conditioning-intervention.md) additionally fits a separate training-only vocabulary for short face-color/face-shape captions. It preserves the full-caption vocabulary and all saved baseline checkpoints.
