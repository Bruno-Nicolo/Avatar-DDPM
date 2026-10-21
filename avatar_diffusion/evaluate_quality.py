"""Measure validation KID with a fixed prompt panel and torch-fidelity Inception."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import time

import torch

from avatar_diffusion.captions import caption_from_attributes
from avatar_diffusion.data import load_normalized_image, read_attributes
from avatar_diffusion.sample_conditional import load_model, load_reference_model, sample_prompt


def select_names(manifest, count, seed):
    """Select distinct validation IDs without reading other splits' metadata."""
    names = sorted(row["image"] for row in manifest["records"] if row["split"] == "validation")
    if count < 1 or count > len(names):
        raise ValueError("Quality sample count must fit the validation split")
    return random.Random(seed).sample(names, count)


def quantize(images):
    """Convert normalized model pixels to the RGB uint8 contract used by Inception."""
    return ((images.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


@torch.no_grad()
def evaluate(checkpoint, weights, manifest_path, data_root, output, count=512, reference=False):
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    from torch_fidelity.metric_kid import kid_features_to_metric

    if count < 128:
        raise ValueError("KID requires at least 128 samples for the fixed subset size")
    if output.exists():
        raise ValueError("Use a new quality evaluation output directory")
    weights_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    if weights_hash != "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2":
        raise ValueError("Expected the official torch-fidelity Inception-2015-12-05 weights")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    manifest_bytes = manifest_path.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    names = select_names(json.loads(manifest_bytes), count, 31415)
    loader = load_reference_model if reference else load_model
    model, vocabulary, saved = loader(checkpoint)
    if saved["config"]["manifest_sha256"] != manifest_hash:
        raise ValueError("Checkpoint and quality panel must use the same manifest")
    output.mkdir(parents=True)
    real, generated, prompts = [], [], []
    started = time.perf_counter()
    for index, name in enumerate(names):
        attributes = read_attributes((data_root / name).with_suffix(".csv"))
        prompt = caption_from_attributes(attributes)
        prompts.append(prompt)
        generated.append(sample_prompt(model, vocabulary, prompt, 42000 + index))
        real.append(torch.from_numpy(load_normalized_image(data_root / name)))
        if (index + 1) % 64 == 0:
            print(f"quality samples {index + 1}/{count}", flush=True)
    sampling_seconds = time.perf_counter() - started
    real, generated = quantize(torch.stack(real)), quantize(torch.stack(generated))
    torch.save(generated, output / "samples.pt")
    extractor = FeatureExtractorInceptionV3(
        "inception-v3-compat", ["2048"], feature_extractor_weights_path=str(weights))
    features = []
    for label, images in (("real", real), ("generated", generated)):
        features.append(torch.cat([extractor(batch)[0] for batch in images.split(8)]))
        print(f"extracted {len(images)} {label} features", flush=True)
    torch.save({"real": features[0], "generated": features[1]}, output / "features.pt")
    # KID compares feature distributions; it does not check whether each prompt was followed.
    metric = kid_features_to_metric(features[0], features[1], kid_subsets=100,
                                    kid_subset_size=128, rng_seed=42, verbose=False)
    result = {"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "manifest_sha256": manifest_hash, "training_steps": saved["step"],
              "training_examples_seen": saved["examples_seen"], "split": "validation",
              "prompt_ids": names, "prompts": prompts, "count_real": count, "count_generated": count,
              "selection_seed": 31415, "generation_seeds": list(range(42000, 42000 + count)),
              "metric": "unbiased polynomial KID", "torch_fidelity_version": version("torch-fidelity"),
              "inception_weights_sha256": weights_hash, "feature_layer": "2048",
              "preprocessing": "32x32 normalized RGB -> rounded uint8 -> torch-fidelity TF-compatible 299x299 bilinear resize",
              "kernel": {"degree": 3, "gamma": "1/2048", "coef0": 1},
              "kid_subsets": 100, "kid_subset_size": 128, "kid_seed": 42,
              "uncertainty": "Standard deviation across overlapping random subsets, not a confidence interval",
              "sampling_seconds": sampling_seconds, "seconds_per_sample": sampling_seconds / count,
              "model_parameters": sum(p.numel() for p in model.parameters()), **metric}
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("prompt_ids", "prompts", "generation_seeds")}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--inception-weights", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--reference", action="store_true", help="Evaluate original SiLU checkpoints explicitly")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.inception_weights, args.manifest, args.data_root, args.output, args.count, args.reference)


if __name__ == "__main__":
    main()
