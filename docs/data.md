# Data preparation (module 1)

## Source and setup

The dataset is [Google Cartoon Set 10k](https://google.github.io/cartoonset/download.html), licensed by Google LLC under CC BY 4.0. The official Google Cloud download returned HTTP 403 in this environment, so this project uses a [Hugging Face copy of the original 10k archive](https://huggingface.co/datasets/cgarciae/cartoonset/resolve/1.0.0/data/cartoonset10k.tgz). Its SHA-256 is `902145ad5096af10ca9ee200b648e2a60e8b6b83dd2f4dc5356817988be8ff43`.

From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p data/raw
curl -L --fail --output data/raw/cartoonset10k.tgz https://huggingface.co/datasets/cgarciae/cartoonset/resolve/1.0.0/data/cartoonset10k.tgz
shasum -a 256 data/raw/cartoonset10k.tgz
tar -xzf data/raw/cartoonset10k.tgz -C data/raw
.venv/bin/python -m avatar_diffusion.prepare_data
```

Compare the `shasum` result with the checksum above before extracting. The archive, extracted PNG/CSV pairs, and generated files stay under `data/` and are ignored by Git. No dependency is installed globally. `prepare_data` reads the extracted directory and writes the split manifest and vocabulary; it does not download or extract the archive.

## What preparation does

Each original image is a 500×500 RGBA PNG paired with a CSV containing 18 integer attributes. The module checks every CSV against the published attribute names and variant counts and checks that every PNG has one CSV. It keeps the source images intact. At load time it composites transparency onto white, converts to RGB, and resizes to the manifest resolution (32×32 by default, or 64×64) with Lanczos filtering. `load_normalized_image` returns a `float32` array with shape `(3, image_size, image_size)` and values `pixel / 127.5 - 1`, in `[-1, 1]`. This fixed formula fits no statistics from validation or test data. Manifest preparation and the training dataset share the preprocessing contract produced by `preprocessing_for(image_size)` in `avatar_diffusion/data.py`. The dataset rejects missing, additional, or different preprocessing settings before reading images; it does not silently accept a manifest describing another transform.

For the 64×64 configuration, use a separate output directory so existing experiment manifests retain their hashes:

```sh
.venv/bin/python -m avatar_diffusion.prepare_data --image-size 64 --output data/prepared/64x64
```

The dataset decodes the original source PNG at the selected resolution. This preserves the same split assignments and training-only vocabulary. See [64×64 experiment notes](resolution-64x64.md) for pipeline verification and the recorded overfit results.

The split uses seed 42. The two most populated eligible `face_color × face_shape` combinations with distinct colors and shapes are reserved for compositional OOD testing. Eligibility requires at least 50 examples in each combination and retention of every observed individual attribute value outside those combinations. The remaining IDs are shuffled deterministically into 80% training, 10% validation, and 10% ordinary test. The module checks that every observed value of all 18 attributes appears in training. It uses metadata to define the split and builds the vocabulary from training records only.

For this archive the held-out pairs are `(face_color=0, face_shape=4)` with 152 images and `(face_color=4, face_shape=6)` with 151 images. Counts are 7,757 train, 969 validation, 971 ordinary test, and 303 compositional OOD. These are integer variant indices from the dataset, not inferred color names.

`prepare_data` writes `data/prepared/manifest.json` with every source filename and its exact split assignment, the held-out pairs, split settings, and preprocessing configuration. The source CSVs retain the 18 attributes; the manifest does not duplicate them. The split algorithm is in `avatar_diffusion/data.py`. The same command writes `data/prepared/vocab.json` from training captions only. Re-running preparation against the checked archive produces identical files. These generated files are ignored by Git and should be retained with experiment artifacts.

The manifest is the saved split for later training and evaluation; the vocabulary is built from the training records in memory during the same run.

## Verification

```sh
.venv/bin/python -m unittest discover -s tests -v
```

The checks cover the compositional boundary, deterministic assignments, missing metadata rejection, transparency handling, normalized range, and tensor layout. The preparation command validates all 10,000 metadata files; it does not load every image into memory.
