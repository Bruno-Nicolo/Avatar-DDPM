# Data preparation (module 1)

## Source and setup

The dataset is [Google Cartoon Set 10k](https://google.github.io/cartoonset/download.html), licensed by Google LLC under CC BY 4.0. The official Google Cloud download returned HTTP 403 in this environment, so this project uses a [Hugging Face copy of the original 10k archive](https://huggingface.co/datasets/cgarciae/cartoonset/resolve/1.0.0/data/cartoonset10k.tgz). Its SHA-256 is `902145ad5096af10ca9ee200b648e2a60e8b6b83dd2f4dc5356817988be8ff43`; preparation refuses a different archive.

From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p data/raw
curl -L --fail --output data/raw/cartoonset10k.tgz https://huggingface.co/datasets/cgarciae/cartoonset/resolve/1.0.0/data/cartoonset10k.tgz
.venv/bin/python -m avatar_diffusion.prepare_data
```

The archive, extracted PNG/CSV pairs, and generated files stay under `data/` and are ignored by Git. No dependency is installed globally.

## What preparation does

Each original image is a 500×500 RGBA PNG paired with a CSV containing 18 integer attributes. The module checks every CSV against the published attribute names and variant counts and checks that every PNG has one CSV. It keeps the source images intact. At load time it composites transparency onto white, converts to RGB, and resizes to 32×32 with Lanczos filtering. `load_normalized_image` returns a `float32` array with shape `(3, 32, 32)` and values `pixel / 127.5 - 1`, in `[-1, 1]`. This fixed formula fits no statistics from validation or test data.

The split uses seed 42. The two most populated eligible `face_color × face_shape` combinations with distinct colors and shapes are reserved for compositional OOD testing. Eligibility requires at least 50 examples in each combination and retention of every observed individual attribute value outside those combinations. The remaining IDs are shuffled deterministically into 80% training, 10% validation, and 10% ordinary test. The module checks that every observed value of all 18 attributes appears in training. It uses metadata to define the split; later training representations and vocabulary will be built from training records only.

For this archive the held-out pairs are `(face_color=0, face_shape=4)` with 152 images and `(face_color=4, face_shape=6)` with 151 images. Counts are 7,757 train, 969 validation, 971 ordinary test, and 303 compositional OOD. These are integer variant indices from the dataset, not inferred color names.

The preparation outputs are:

| File | Purpose |
| --- | --- |
| `data/prepared/manifest.json` | Paths, 18 attributes per image, split assignments, seed, source hash, and preprocessing configuration. |
| `data/prepared/stats.json` | Split counts, held-out pair counts, and values present in training. |
| `data/prepared/preview.png` | Eight training images shown at 32×32, enlarged with nearest-neighbor display for visual inspection. |

The next module will read the manifest and create deterministic captions and a tokenizer vocabulary from the training records only.

## Verification

```sh
.venv/bin/python -m unittest discover -s tests -v
```

The checks cover the compositional boundary, deterministic assignments, missing metadata rejection, transparency handling, normalized range, and tensor layout. The preparation command also validates all 10,000 metadata files and checks a few normalized training images; it does not load every image into memory.
