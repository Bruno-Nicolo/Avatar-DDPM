# Captions and tokenizer (module 2)

Run [data preparation](data.md) once to write both `data/prepared/manifest.json` and `data/prepared/vocab.json`:

```sh
.venv/bin/python -m avatar_diffusion.prepare_data
```

## Caption contract

`caption_from_attributes` visits the 18 documented attributes in one fixed order and uses the visual phrases in `attribute_labels.py`. A caption can say `a cartoon avatar with a long chin, outward angled eyes, visible eyelashes, ...`. Captions contain no numeric variant indices. The phrases were checked against training images; Google publishes only indices, so these descriptions are approximate project annotations rather than official variant names. Similar artwork variants, especially hairstyles, may share one phrase. The `face_color` and `face_shape` phrases remain distinct for every value so the held-out combinations remain distinct in text.

Captions are generated from the source CSV attributes when needed. There is no caption cache to maintain: the same record always produces the same text.

## Vocabulary contract

The tokenizer lowercases text and separates words, commas, and periods. It uses four special tokens: `<pad>`, `<unk>`, `<bos>`, and `<eos>`. `Vocabulary.from_training_captions` receives **only** records whose split is `train`; token frequencies determine a deterministic token order. `maximum_caption_length` determines the padded length by combining the longest tokenized value of each of the 18 attributes through the same caption formatter and tokenizer. This includes the prefix, commas, final period, and BOS/EOS, even when that combination never appears in training. `Vocabulary.encode` returns integer IDs and a Boolean attention mask. Unknown words map to `<unk>`; overlong prompts raise an error instead of being silently truncated.

For the current split, 7,757 training captions produce 135 vocabulary entries. The supported structured maximum is **82 tokens**, including start and end markers; the longest observed training caption uses only 79. The split construction checks that every observed individual attribute value appears in training. Validation and test captions are never used to fit the vocabulary; capacity comes from the predefined attribute labels.

The historical demo checkpoint embeds a limit of 79 and learned positional embeddings of that size. It still rejects prompts above 79 tokens. Regenerating the vocabulary fixes new training runs; it does not extend positions already learned by a saved model. Such checkpoints require a new training run with the corrected capacity before they support every structured combination.

`prepare_data` computes the split once, saves the manifest, and fits `data/prepared/vocab.json` from training records in the same run. The text encoder will load its token IDs and padded length from this file.

The [conditional model](conditional.md) converts the ID and mask arrays into tensors for a two-layer Transformer trained from scratch. Its token representations feed cross-attention in the U-Net. Words used in the captions, including `blue`, have a learned token, but a free-form prompt is still outside the structured caption format used for training. A glasses-color phrase may describe metadata that is not visible when an avatar has no glasses.

## Verification

The development suite was run before delivery cleanup. Its recorded final
result is retained in `report/evidence/final-evaluation/code-tests.log`.

The development text tests checked label coverage, numeric-free captions, distinct OOD attribute phrases, stable caption order, padding, and a validation-only color word that must stay outside the vocabulary.
