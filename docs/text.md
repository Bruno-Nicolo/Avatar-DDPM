# Captions and tokenizer (module 2)

Run this module after [data preparation](data.md):

```sh
.venv/bin/python -m avatar_diffusion.prepare_text
```

## Caption contract

`caption_from_attributes` visits the 18 documented attributes in one fixed order. It replaces underscores in attribute names with spaces, keeps the integer variant indices from the metadata, and joins the fields into one sentence. For example, a caption starts with `a cartoon avatar with chin length 2, eye angle 2, eye lashes 1, ...`. The values are dataset indices; `face color 10` is not a claim that the color has a particular English name. The same record always produces the same caption.

All split captions are written to `data/prepared/captions.jsonl`, one `{id, split, caption}` object per line. This is a deterministic transformation of each record's metadata, with no model or fitted statistics.

## Vocabulary contract

The tokenizer lowercases text and separates words, integer values, commas, and periods. It uses four special tokens: `<pad>`, `<unk>`, `<bos>`, and `<eos>`. `Vocabulary.from_training_captions` receives **only** rows whose split is `train`; token frequencies determine a deterministic token order, and the longest training caption determines the padded length. `Vocabulary.encode` returns integer IDs and a Boolean attention mask. Unknown words map to `<unk>`; overlong prompts raise an error instead of being silently truncated.

For the current split, 7,757 training captions produce 139 vocabulary entries and a padded length of 77 tokens including start and end markers. After fitting, the module encodes validation, ordinary test, and OOD captions to check their unknown-token counts. All three have zero unknown tokens because every observed individual attribute value is present in training. These checks do not modify the vocabulary.

The output files are `data/prepared/vocab.json`, `data/prepared/captions.jsonl`, and `data/prepared/text_stats.json`. `vocab.json` records the hash of the input manifest so a later model can confirm that its tokenizer matches the saved split.

The next module will convert the ID and mask arrays into tensors for a text encoder trained from scratch. The encoder will provide token representations to cross-attention in the U-Net. Natural words absent from the training captions, such as `blue`, map to `<unk>`; this first tokenizer cannot give such words learned color semantics. Prompts using the metadata attribute names and indices are the supported format at this stage.

## Verification

```sh
.venv/bin/python -m unittest discover -s tests -v
```

The text tests check stable caption order, padding and unknown-token behavior, and a synthetic validation-only value that must stay outside the vocabulary. The real-data preparation checks all 10,000 generated captions after the training vocabulary has been fixed.
