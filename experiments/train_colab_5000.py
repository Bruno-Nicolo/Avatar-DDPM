"""Train the frozen 5,000-image GELU experiment on a Colab GPU."""

import hashlib
import json
from pathlib import Path

import torch

from avatar_diffusion.captions import Vocabulary
from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.reproducibility import configure, environment
from avatar_diffusion.train import build_parser, train


PROTOCOL = Path("experiments/results/gelu-5000-100epochs-protocol.json")
OUTPUT = Path("/content/drive/MyDrive/avatar-diffusion/gelu-5000-100epochs/model")


def check_inputs():
    """Verify frozen sources and the exact train/validation inputs before training."""
    protocol = json.loads(PROTOCOL.read_text())
    for filename, expected in protocol["sha256"].items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen input changed: {filename}")
    vocabulary = Vocabulary.load(Path(protocol["vocabulary"]))
    names = json.loads(Path(protocol["selection"]).read_text())["images"]
    data = AvatarDataset(Path(protocol["manifest"]), Path(protocol["data_root"]),
                         "train", vocabulary=vocabulary, selection=names)
    validation = AvatarDataset(Path(protocol["manifest"]), Path(protocol["data_root"]),
                               "validation", 128, vocabulary)
    if len(data) != 5000 or set(data.names) & set(validation.names):
        raise ValueError("Expected 5,000 train-only examples and disjoint validation")
    for dataset, field in ((data, "train_fingerprint"), (validation, "validation_fingerprint")):
        if dataset.fingerprint() != protocol[field]:
            raise ValueError(f"Dataset content differs: {field}")
        if any((ids == 1).any().item() for ids, valid in dataset.encoded):
            raise ValueError("A frozen caption encodes unknown tokens")
    return protocol


def main():
    """Start from scratch, or resume exactly the existing compatible GPU run."""
    protocol = check_inputs()
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Colab; this experiment must not start on CPU")
    configure(42, 4)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = {
        "environment": environment(), "gpu": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "attention_backend": "math", "precision": "float32; TF32 disabled; no AMP",
        "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
    }
    runtime_path = OUTPUT.parent / "runtime.json"
    if runtime_path.exists() and json.loads(runtime_path.read_text()) != runtime:
        raise ValueError("Colab environment/GPU changed; exact resume refused. Do not bypass provenance checks")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    runtime_path.write_text(json.dumps(runtime, indent=2) + "\n")
    args = build_parser().parse_args([
        "--conditional", "--vocab", protocol["vocabulary"],
        "--manifest", protocol["manifest"], "--data-root", protocol["data_root"],
        "--training-selection", protocol["selection"], "--validation-images", "128",
        "--steps", "31300", "--batch-size", "16", "--timesteps", "100",
        "--base-channels", "32", "--learning-rate", "0.0002", "--seed", "42",
        "--device", "cuda", "--threads", "4", "--log-every", "313",
        "--checkpoint-every", "313", "--eval-every", "3130", "--samples", "4",
        "--output", str(OUTPUT),
    ])
    checkpoint = OUTPUT / "checkpoint.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["step"] == 31300:
            if saved["examples_seen"] != 500000 or saved["sampler"] != {"epoch": 100, "next_batch": 0}:
                raise ValueError("Final checkpoint does not match the declared epoch budget")
            config = saved["config"]
            if (config["architecture"] != "gelu_course"
                    or config["train_source_sha256"] != protocol["train_fingerprint"]
                    or config["validation_source_sha256"] != protocol["validation_fingerprint"]
                    or config["environment"] != runtime["environment"]
                    or saved["training_images"] != sorted(json.loads(Path(protocol["selection"]).read_text())["images"])):
                raise ValueError("Completed checkpoint provenance does not match this experiment")
            for name, digest in config["source_sha256"].items():
                if digest != protocol["sha256"][f"avatar_diffusion/{name}"]:
                    raise ValueError("Completed checkpoint source differs")
            print("Training already completed: 100 epochs, 500,000 examples. No continuation.")
            return
        args.resume = checkpoint
    result = train(args)
    if result["examples_seen"] != 500000 or result["epochs_seen"] != 100:
        raise ValueError("Training did not complete exactly 100 epochs")


if __name__ == "__main__":
    main()
