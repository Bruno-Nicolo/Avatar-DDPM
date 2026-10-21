> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# Course-style model

The refactor follows the explicit PyTorch steps used in the supplied CNN,
U-Net and Transformer lessons. It does not import their pretrained models or
change the exam requirement to train the generator and text encoder from scratch.

## Architecture

For base width 32, the U-Net receives `(B, 3, 32, 32)` noisy RGB pixels. Two fixed
coordinate channels produce `(B, 5, 32, 32)`. The encoder produces 32 channels at
32×32 and 64 channels at 16×16. The bottleneck has 64 channels at 8×8. Its 64
spatial queries attend to the valid caption tokens. The decoder upsamples to
16×16 and 32×32, concatenating the corresponding encoder features before each
residual block. The output convolution predicts three noise channels.

The timestep has a sinusoidal embedding followed by an MLP; each residual block
adds a projected time bias. Sine/cosine are positional encodings, not learned
activation choices. The text encoder uses 64-dimensional token and position
embeddings, two Transformer layers, four attention heads and padding masks.

| Use | Course function | Notes section |
| --- | --- | --- |
| U-Net, time MLP and attribute judge | GELU | 4.10 |
| Transformer feed-forward layers | GELU | 4.10 |
| Attention normalization | Softmax | 4.11 |
| Predicted Gaussian noise against injected noise | MSE | 5.1 |
| Judge's color and shape classification | Cross Entropy | 5.5 |

Gaussian noise has positive and negative values, so the final prediction has no
activation. Sampling clips the estimated clean image to `[-1, 1]`; this numerical
constraint is not a replacement for a network activation. KID and pixel RMSE are
evaluation metrics, not additional training losses.

## Readability changes

The model can be read in this order:

1. `TextEncoder.forward`: sum token and position embeddings, run two Transformer
   layers with a padding mask, and normalize the resulting token features.
2. `UNet.forward`: encode the noisy image at 32×32 and 16×16, process the 8×8
   bottleneck, then decode with the saved encoder features. Local names include
   their resolution (`encoded16`, `decoded32`) so skip connections are explicit.
3. `ConditionalUNet.condition`: turn the 8×8 grid into 64 queries, attend to the
   caption tokens, add the attention output, and restore the spatial layout.
4. `DDPM.loss`: create a noisy image, predict the injected noise, and compute MSE.
5. `DDPM.sample`: start with Gaussian noise and repeat the reverse step. Estimate
   and clip the clean image, compute the posterior mean, then add posterior noise
   unless this is the final step.

For the forward process, `cumulative_alphas[t]` is the product of `1 - beta`
through step `t`. A noisy image is
`sqrt(cumulative_alpha) * clean + sqrt(1 - cumulative_alpha) * noise`.
Sampling solves the same equation for the estimated clean image. The two
posterior coefficients weight that estimate and the current noisy image.
These schedule tensors are declared explicitly as PyTorch buffers: they move
with the model but are not learned parameters. The two derived mean coefficients
are recomputed when constructing the DDPM and are not stored in checkpoints.

The model assumes 32×32 RGB images, matching token IDs and Boolean masks, at
least one valid token per caption, and at least 21 diffusion steps for this
scaled schedule. Redundant input checks are omitted; tensor operations use
PyTorch's usual errors. Device placement uses the input tensor's device, with no
hardware detection. Supplying a generator keeps the sampling noise reproducible.
`sample(generator=None, context=None)` always generates one image, keeping the
batch dimension: `(1, 3, 32, 32)`. It uses the DDPM buffers' device. Grids and
evaluations call it once per seed, so each image has its own random stream.

The timestep embedding assumes the U-Net's channel width is a multiple of eight,
as required by its GroupNorm layers. It directly concatenates equal sine and
cosine halves; there is no separate odd-width padding path.

`train.py` separates option validation, dataset loading, configuration and
semantic teacher preparation into named functions. It constructs a new model and
optimizer for each run, then trains with a standard PyTorch `DataLoader`.
Checkpoints save weights, model dimensions, vocabulary and evaluation metadata;
optimizer state and random-state snapshots stay out of them. The checkpoint
loader reconstructs the GELU model and its saved vocabulary. Output directory
creation belongs to `save_image`.

`train.py` replaces `train_unconditional.py`; the same entry point supports the
unconditional baseline and conditional model. `conditional_unet.py` owns the
conditioning path, while `text_encoder.py` owns the Transformer. The U-Net forward
pass exposes bottleneck conditioning, upsampling and skip concatenations as
separate operations. Image export is shared by sampling and the demo. The README
contains current commands; the original narrative is in `development-history.md`.

`images.py` converts normalized tensors to rounded RGB bytes for PNG export,
preview grids and KID. `data.split_names` supplies the same sorted manifest
selection to datasets and evaluators. The vocabulary caches its token-to-ID map
instead of rebuilding it for each caption.

The custom epoch sampler, file fingerprints, RNG snapshots, parent-initialization
checks and exact resume path have been removed for teaching simplicity. The
initial seed is still set. The optional teacher uses a fixed semantic recipe
with practical captions and PyTorch's `WeightedRandomSampler`. The CLI exposes
only the eight run options documented in [training](training.md). AdamW, normalization, coordinate channels, caption
rules, tokenizer, schedule and reverse diffusion equations are unchanged.

## Checkpoint loading and historical evidence

`sample_conditional.py` exposes `load_model`, `sample_prompt` and `save_image`
for the demo and evaluators; it has no command-line entry point. Its loader
reconstructs the GELU model from the saved dimensions and vocabulary, then loads
the weights without checking the architecture label. The attribute judge loader
still requires `activation = "gelu"`.

Historical model loaders and their command-line switches have been removed.
Use the original revision to reproduce archived comparisons. The user-selected
demo uses the GELU generic-caption candidate at
`checkpoints/generic-caption-conditioning-pilot/candidate/checkpoint.pt`.
Against the previous semantic demo, measured short-prompt hair control and KID
improve, while complete-caption face shape and beard regress. Generic targets
use grouped Cross Entropy, with no added architecture or activation. See the
[completed comparison](generic-caption-conditioning.md). Earlier failed
absolute automatic and visual gates remain unchanged by this explicit user choice.

Frozen experiment hashes still refer to the pre-refactor revision
`43e6995070623fc1f047941345a479920baae15a`. They are not updated to make a changed
experiment appear identical. Reproduce those experiments at that revision.

## Current GELU run

The frozen protocol is `experiments/results/course-gelu-training-protocol.json`.
It uses exactly the reference's 1,024 train IDs, 128 validation IDs, source-image
fingerprints, seed 42, batch size 16 and 32,000 updates. The vocabulary was rebuilt
from 7,757 training captions and matches the reference's 129 tokens / 82-token
capacity. All selected training images are finite; all training and validation
captions encode without unknown tokens.

The independent GELU judge completed 10 epochs. Its selected validation accuracy
is 95.87% for face color and 63.26% for face shape; shape-based conclusions remain
limited by this judge. Both generators will be reevaluated with this same judge.
These scores cannot be substituted into historical reports that used another judge.

`experiments/run_course_gelu.py` runs training, matched reference/course KID and
conditioning evaluations, and the paired quality comparison sequentially. It
checks frozen input hashes and stops if a stage fails. It never changes the demo.
The local run writes `data/runs/course-gelu-1024-32000/status.json` and `run.log`.
Numeric completion still requires the saved 32-case short-prompt protocol and
visual preservation review before considering promotion. No 48k continuation is
scheduled.
