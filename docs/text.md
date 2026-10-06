# Captions and tokenizer (module 2)

Run [data preparation](data.md) once to write both `data/prepared/manifest.json` and `data/prepared/vocab.json`:

```sh
.venv/bin/python -m avatar_diffusion.prepare_data
```

## Caption contract

`caption_from_attributes` visits the 18 documented attributes in one fixed order and uses the visual phrases in `attribute_labels.py`. A caption can say `a cartoon avatar with a long chin, outward angled eyes, visible eyelashes, ...`. Captions contain no numeric variant indices. The phrases were checked against training images; Google publishes only indices, so these descriptions are approximate project annotations rather than official variant names. Similar artwork variants, especially hairstyles, may share one phrase. The `face_color` and `face_shape` phrases remain distinct for every value so the held-out combinations remain distinct in text.

Captions are generated from the source CSV attributes when needed. There is no caption cache to maintain: the same record always produces the same text.

## Vocabulary contract

The tokenizer lowercases text and separates words, commas, and periods. It uses four special tokens: `<pad>`, `<unk>`, `<bos>`, and `<eos>`. `Vocabulary.from_training_captions` receives **only** records whose split is `train`; token frequencies determine a deterministic token order. The padded length comes from `caption_max_length(fields)`, which constructs a caption using the longest phrase for each selected attribute and counts its tokens plus BOS/EOS. It depends on the fixed caption schema, not on observed validation/test captions. Training captions exceeding that schema capacity are rejected. `Vocabulary.encode` returns integer IDs and a Boolean attention mask. Unknown words map to `<unk>`; overlong prompts raise an error instead of being silently truncated.

For the current split, 7,757 training captions produce 135 vocabulary entries. The observed training maximum is 79 tokens, but newly prepared full-caption vocabularies allocate 82 tokens including start and end markers. The bound is 4 prefix tokens + 58 tokens across the longest eighteen phrases + 17 commas + 1 period + 2 markers. Face-pair captions allocate 15 tokens; face-pair-hair captions allocate 21. Their preparation commands pass the selected fields explicitly. The split construction checks that every observed individual attribute value appears in training. Validation and test captions are never used to fit the vocabulary.

`prepare_data` computes the split once, saves the manifest, and fits `data/prepared/vocab.json` from training records in the same run. The text encoder will load its token IDs and padded length from this file.

The [conditional model](conditional.md) converts the ID and mask arrays into tensors for a two-layer Transformer trained from scratch. Its token representations feed cross-attention in the U-Net. Words used in the captions, including `blue`, have a learned token, but a free-form prompt is still outside the structured caption format used for training. A glasses-color phrase may describe metadata that is not visible when an avatar has no glasses.

## Verification

```sh
.venv/bin/python -m unittest discover -s tests -v
```

The 54-check suite passes, including unseen maximum-length combinations for all three caption styles, unchanged training-only word mappings, overlong-input rejection, and a full 82-token forward/backward pass through a conditional 64×64 model. The final positional embedding receives a finite nonzero gradient in that synthetic maximum-length test. Exact training continuation tests also pass.

The [focused conditioning pilot](conditioning-intervention.md) additionally fits a separate training-only vocabulary for short face-color/face-shape captions. It preserves the full-caption vocabulary and all saved baseline checkpoints.

## Capacity correction — 2026-10-06

Both active full-caption vocabularies (`data/prepared/vocab.json` and `data/prepared/64x64/vocab.json`) were regenerated with capacity 82. Their 135 token IDs are identical to the previous versions and both split manifests are byte-identical. The [coverage verification](text-capacity-verification.json) confirms that all 10,000 real structured captions encode without unknown tokens or length failures: 7,757 training, 969 validation, 971 ordinary-test and 303 OOD captions. Observed maxima are 79, 78, 80 and 78 respectively. Test metadata was used only to verify coverage after preparation.

Archived vocabularies and trained checkpoints retain their original capacities. In particular, the previous full-split 64×64 checkpoint still has its recorded 79-token limit; its measurements are historical evidence. New training uses the regenerated vocabulary. Do not resize the archived checkpoint's learned positional table or resume it with the new vocabulary: a new 82-position model needs fresh training. This correction fixes accepted input length, not image quality, semantic control or training convergence. Positions beyond the observed training length are not trained by ordinary training captions; the synthetic gradient check verifies that the path works when those positions are valid.
