# Training caption label audit

Original training images show inconsistencies in the hand-written descriptions
of numeric hair/facial-hair metadata. These descriptions are project annotations,
not names supplied by Google. A concrete case: hair ID16 shows short curls but
was described as `long tight curls`; IDs25/78 show long waves; facial-hair ID5
shows a mustache but was described as a small goatee; ID11 shows a full beard but
was described as light stubble. Numeric metadata and image files are unchanged.

Assistant visual review covers all 111 hairstyle IDs and all 15 facial-hair IDs,
using training-only 500x500 originals. Five `all-hair-*.png` sheets and the facial-
hair sheet record representative images with OLD labels. Focused sheets show
17 images for six hair IDs and 18 images for six facial-hair IDs. `changes.json`
and `facial-hair-changes.json` record old/new descriptions and exact source IDs.
66 hair descriptions and six facial-hair descriptions were revised. Ambiguous
jaw-length hair uses bob/medium descriptions instead of asserting long hair;
texture and arrangement are separated with ordinary descriptive phrases.

`avatar_diffusion/attribute_labels.py` contains corrected descriptions. The local
training vocabulary was regenerated from all 7,757 train captions only, with
no unknown tokens. Capacity remains 82; the vocabulary now has 129 tokens.
`corrected-vocab.json` preserves the derived artifact. Splits, numeric metadata,
training selections, architecture and inference were not changed. All 113 tests
pass. Exact seed42 user-prompt demo output still matches the prior recorded PNG.

The short-prompt pilot was stopped before candidate completion to avoid extending
inconsistent supervision; its full-control checkpoint is preserved under
`checkpoints/short-prompt-aborted-34000`. No candidate semantic/quality decision
is claimed. The proposed executable prototype and its tests were removed; its
source is preserved in commit `7809e77` and the frozen protocol remains available.

This is assistant annotation review, not independent human validation. Most
styles have one representative; focused IDs have repeated images. Caption-label
noise can impede learning, but this audit does not prove it causes all old/new
demo differences. Face shape and the remaining attributes were not audited here. Quality reports
now record actual prompt strings, and their comparator rejects missing/changed
text. This prevents corrected descriptions from silently changing a comparison.
Most importantly, changing captions does not repair learned weights: the reported
prompt issue remains unresolved in the current demo. A new training run with
corrected captions is required. Its text diversity should be evaluated separately
on the frozen short requests and existing quality/color panels. Existing checkpoint
vocabularies remain self-contained; do not rewrite requested prompts or weaken
strict resume provenance checks to bridge changed caption semantics.
