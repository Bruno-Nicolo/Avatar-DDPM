"""Random-state snapshots and environment records for exact training continuation."""

import os
import platform
import random

import numpy as np
import PIL
import torch


def configure(seed: int, threads: int) -> None:
    """Seed all RNGs and require deterministic operations on the chosen backend."""
    if threads < 1:
        raise ValueError("threads must be positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def environment() -> dict:
    """Record software and execution settings that can affect numerical results."""
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": str(torch.__version__), "numpy": np.__version__, "pillow": PIL.__version__,
        "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def capture_rng(device: torch.device, training_generator: torch.Generator) -> dict:
    """Use only tensors and primitive types so checkpoints load with weights_only=True."""
    numpy_state = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": {"algorithm": numpy_state[0], "keys": numpy_state[1].tolist(),
                  "position": numpy_state[2], "has_gauss": numpy_state[3], "cached_gaussian": numpy_state[4]},
        "torch_cpu": torch.get_rng_state(), "training_generator": training_generator.get_state(),
    }
    if device.type == "cuda":
        state["accelerator"] = torch.cuda.get_rng_state_all()
    elif device.type == "mps":
        state["accelerator"] = torch.mps.get_rng_state()
    return state


def restore_rng(state: dict, device: torch.device, training_generator: torch.Generator) -> None:
    """Restore RNGs after model/optimizer initialization and checkpoint loading."""
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state["algorithm"], np.array(numpy_state["keys"], dtype=np.uint32),
                         numpy_state["position"], numpy_state["has_gauss"], numpy_state["cached_gaussian"]))
    torch.set_rng_state(state["torch_cpu"])
    training_generator.set_state(state["training_generator"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["accelerator"])
    elif device.type == "mps":
        torch.mps.set_rng_state(state["accelerator"])
