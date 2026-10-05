"""Measure KID on deterministic, previously uninspected ordinary or OOD prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

from avatar_diffusion.captions import CAPTION_STYLES, caption_from_attributes
from avatar_diffusion.data import load_normalized_image, read_attributes
from avatar_diffusion.ddpm import DDPM, UNet
from avatar_diffusion.sample_conditional import load_model, sample_prompt


def choose_records(manifest: dict, data_root: Path, split: str, count: int,
                   excluded: set[str], seed: int = 42) -> list[str]:
    """Select test IDs reproducibly, with equal quotas for the two OOD pairs."""
    if count < 100:
        raise ValueError("KID requires at least 100 images per distribution")
    rng = random.Random(seed)
    if split == "test":
        pool = sorted(row["image"] for row in manifest["records"]
                      if row["split"] == "test" and row["image"] not in excluded)
        return rng.sample(pool, count)
    if split != "compositional_ood" or count % 2:
        raise ValueError("OOD count must be even and split must be test or compositional_ood")
    groups = defaultdict(list)
    for row in manifest["records"]:
        if row["split"] != "compositional_ood" or row["image"] in excluded:
            continue
        attrs = read_attributes((data_root / row["image"]).with_suffix(".csv"))
        groups[attrs["face_color"], attrs["face_shape"]].append(row["image"])
    heldout = [tuple(pair) for pair in manifest["split"]["heldout_pairs"]]
    if len(heldout) != 2 or set(groups) != set(heldout):
        raise ValueError("Expected two held-out color-shape pairs")
    return [name for pair in heldout for name in rng.sample(sorted(groups[pair]), count // 2)]


def _png(image: torch.Tensor, path: Path) -> None:
    pixels = ((image.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    Image.fromarray(pixels).save(path)


def evaluate(checkpoint: Path, manifest_path: Path, data_root: Path, output: Path,
             split: str, count: int, excluded_metrics: tuple[Path, ...] = ()) -> dict:
    """Save matched real/generated PNGs and score their Inception features with KID."""
    import torch_fidelity

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    manifest_bytes = manifest_path.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    conditional = "text" in saved["config"]
    if conditional:
        model, vocabulary, _ = load_model(checkpoint)
        fields = CAPTION_STYLES[saved["config"]["text"].get("caption_style", "full")]
    else:
        config = saved["config"]
        model = DDPM(UNet(config["base_channels"], config["image_size"]), config["timesteps"])
        model.load_state_dict(saved["model"])
        model.eval()
    if saved["config"]["manifest_sha256"] != manifest_hash:
        raise ValueError("Checkpoint and evaluation manifest differ")
    excluded = {row["image"] for path in excluded_metrics
                for row in json.loads(path.read_text())["rows"]}
    names = choose_records(manifest, data_root, split, count, excluded)
    selection = {"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                 "manifest_sha256": manifest_hash, "split": split, "selection_seed": 42,
                 "generation_seed_start": 100_000, "excluded_source_ids": len(excluded),
                 "records": [{"image": name, "seed": 100_000 + index} for index, name in enumerate(names)]}
    output.mkdir(parents=True, exist_ok=True)
    selection_path = output / "selection.json"
    if selection_path.exists():
        if json.loads(selection_path.read_text()) != selection:
            raise ValueError("Output contains a different quality-evaluation selection")
    else:
        selection_path.write_text(json.dumps(selection, indent=2) + "\n")
    generated_dir, real_dir = output / "generated", output / "real"
    generated_dir.mkdir(exist_ok=True)
    real_dir.mkdir(exist_ok=True)
    started = time.perf_counter()
    generated_this_run = 0
    for index, name in enumerate(names):
        generated_path, real_path = generated_dir / f"{index:04d}.png", real_dir / f"{index:04d}.png"
        if not real_path.exists():
            _png(torch.from_numpy(load_normalized_image(data_root / name, saved["config"]["image_size"])), real_path)
        if not generated_path.exists():
            generated_this_run += 1
            if conditional:
                attrs = read_attributes((data_root / name).with_suffix(".csv"))
                prompt = caption_from_attributes(attrs, fields)
                image = sample_prompt(model, vocabulary, prompt, 100_000 + index)
            else:
                generator = torch.Generator().manual_seed(100_000 + index)
                image = model.sample(1, torch.device("cpu"), generator)[0]
            _png(image, generated_path)
        if (index + 1) % 32 == 0:
            print(f"prepared {index + 1}/{count} matched images", flush=True)
    preparation_seconds = time.perf_counter() - started
    if len(list(generated_dir.glob("*.png"))) != count or len(list(real_dir.glob("*.png"))) != count:
        raise ValueError("Quality-evaluation directories contain an unexpected number of PNGs")
    started = time.perf_counter()
    score = torch_fidelity.calculate_metrics(input1=str(generated_dir), input2=str(real_dir),
                                             cuda=False, kid=True, kid_subset_size=100,
                                             kid_subsets=50, rng_seed=42, batch_size=32,
                                             samples_shuffle=False, cache=False,
                                             save_cpu_ram=True, verbose=False)
    feature_seconds = time.perf_counter() - started
    weights = Path(torch.hub.get_dir()) / "checkpoints" / "weights-inception-2015-12-05-6726825d.pth"
    result = {**selection, "model_type": "conditional" if conditional else "unconditional",
              "image_size": saved["config"]["image_size"], "pixel_range": "RGB uint8 [0,255]",
              "feature_extractor": "torch-fidelity inception-v3-compat",
              "feature_extractor_weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
              "torch_fidelity_version": torch_fidelity.__version__,
              "kid_subset_size": 100, "kid_subsets": 50,
              "kid_mean": score["kernel_inception_distance_mean"],
              "kid_std": score["kernel_inception_distance_std"],
              "generated_images_this_run": generated_this_run,
              "preparation_seconds": preparation_seconds, "feature_seconds": feature_seconds}
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/conditional-full-32x32-step5000/checkpoint.pt"))
    parser.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/conditional-quality-test"))
    parser.add_argument("--split", choices=("test", "compositional_ood"), default="test")
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--exclude-metrics", type=Path, action="append", default=[])
    args = parser.parse_args()
    evaluate(args.checkpoint, args.manifest, args.data_root, args.output,
             args.split, args.count, tuple(args.exclude_metrics))


if __name__ == "__main__":
    main()
