"""Set initial random seeds and describe the execution environment."""

import platform
import random

import numpy as np
import PIL
import torch


def configure(seed: int, threads: int) -> None:
    """Seed Python, NumPy and PyTorch before creating the model and loading batches."""
    if threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(threads)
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
    }
