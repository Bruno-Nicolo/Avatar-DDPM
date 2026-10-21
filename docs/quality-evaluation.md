> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# Validation image quality

Training, sampling and evaluation use GELU. Frozen historical runs require their original revision; see [course model notes](course-model.md).

`avatar_diffusion.evaluate_quality` computes polynomial KID through the installed
`torch-fidelity` implementation. It loads a saved conditional model and compares
generated images with validation images. The evaluator does not train the model
or select images from test/OOD. Its steps are: generate images, convert pixels,
extract Inception features, and compute KID. Feature tensors are named `real`
and `generated`, including in the saved file.

## Fixed protocol

Select 512 distinct validation image IDs with Python `random.Random(31415)`
from the sorted manifest. Generate one image per complete caption, using seeds
42000 through 42511. Compare with the same 512 real avatars. Both arms use
identical prompts and noise streams. The metric measures the generated image
distribution; it does not test whether individual attributes obey the prompt.

Both real and generated images use normalized 32×32 RGB. Convert them to
uint8 with clipping to [−1, 1], `(x + 1) * 127.5` and rounding. The library
performs its TensorFlow-compatible bilinear resize to 299×299 and Inception
normalization. Use the 2,048-dimensional features, degree-three polynomial
kernel with gamma 1/2048 and coefficient 1, 100 random subsets of 128 images,
and metric RNG seed 42. Values are reported without multiplying by 100.

The Inception-2015-12-05 weights are converted from the TensorFlow weights and
distributed by the [torch-fidelity authors](https://github.com/toshas/torch-fidelity).
Expected SHA-256:
`6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2`.
The evaluator requires this local weights file; it does not verify its hash or
download weights implicitly. This pretrained network is used only for the
metric; the generator and text encoder remain trained from scratch.

## Run

Install the optional metrics dependency with
`.venv/bin/pip install -r requirements-metrics.txt`. Obtain the published weights
from the library's release URL and save them under the ignored `data/cache/metrics/`:

[Inception weights](https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth).

```sh
.venv/bin/python -m avatar_diffusion.evaluate_quality \
  --checkpoint data/runs/caption-ablation-full/checkpoint.pt \
  --inception-weights data/cache/metrics/weights-inception-2015-12-05-6726825d.pth \
  --output data/runs/training-duration-control-quality
```

The CLI has four options: `--checkpoint`, `--inception-weights`, `--output` and
`--count`. The first three select the model, local metric weights and output
folder. `--count` controls evaluation size and cost; its default is 512 and its
minimum is 128. The manifest and raw-data paths are fixed to
`data/prepared/manifest.json` and `data/raw/cartoonset10k/`.

Use a new output directory for the 8,000-update checkpoint. The result records
all prompt IDs and seeds, paths to the checkpoint, manifest and metric weights,
the library version, sample counts, subset settings, sampling time and parameters.
Generated pixels and real/generated feature tensors are saved alongside it.

## Interpretation

Lower KID indicates closer feature distributions. The reported standard
deviation is dispersion across **overlapping random subsets**, not a confidence
interval or evidence from independent training runs. A small difference on
512 samples cannot establish a quality gain by itself. Inception was trained on
natural images, and upsampling 32×32 cartoons does not recover missing details.
Inspect the fixed-seed grids and report conditioning/preservation metrics
alongside KID. No automatic promotion is performed by this command.

`experiments.compare_quality` also reports a **full-panel** KID difference and
an empirical paired bootstrap interval. It resamples the 512 prompt triples
(real image, control sample, candidate sample) together, with 1,000 draws and
seed 42. It reuses the library's polynomial kernel and unbiased MMD, computing
kernels in float64. This differs from the mean of the 100 subset scores above;
both estimates are reported explicitly. The interval reflects this sampled
prompt panel, not independent training runs. Negative differences favor the
candidate. Matching panel, weights, library version and metric settings are
required; real feature tensors must be identical.

```sh
.venv/bin/python -m experiments.compare_quality \
  data/runs/training-duration-control-quality/metrics.json \
  data/runs/training-duration-candidate-quality/metrics.json \
  --output data/runs/training-duration-quality-comparison.json
```
