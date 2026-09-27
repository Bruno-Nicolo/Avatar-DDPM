# Unconditional DDPM baseline — 5,000 steps

This versioned snapshot preserves the trained 32×32 baseline separately from mutable files under `data/runs/`. Keep this directory unchanged when continuing training; write future runs under `data/runs/`.

- 283,075 parameters; 100 diffusion steps; training seed 42.
- 7,757 training images, 969 validation images; 20.58 epochs.
- Fixed validation noise MSE: **0.0184016628**. Step 5,000 was also the best validation checkpoint.
- `checkpoint.pt` contains model, optimizer, RNG states, sampler cursor, training/validation histories, configuration and source hashes (format 3).
- `config.json` retains the original run arguments and environment. `metrics.json`, `samples.png`, and `learning-curve.png` record the observed result.
- `SHA256SUMS` verifies the copied artifacts. The original data remains separately prepared as described in [data preparation](../../docs/data.md).

## Load for inference

From the repository root, after installing `requirements.lock.txt`:

```python
import torch
from avatar_diffusion.ddpm import DDPM, UNet

saved = torch.load(
    "checkpoints/unconditional-32x32-step5000/checkpoint.pt",
    map_location="cpu",
    weights_only=True,
)
model = DDPM(UNet(saved["config"]["base_channels"]), saved["config"]["timesteps"])
model.load_state_dict(saved["model"])
model.eval()
samples = model.sample(4, torch.device("cpu"), generator=torch.Generator().manual_seed(42))
```

## Continue training

Exact continuation requires the recorded environment and the same prepared dataset. The trainer verifies their configuration and hashes. Use a new output directory to preserve this snapshot:

```sh
.venv/bin/python -m avatar_diffusion.train_unconditional \
  --device cpu --threads 4 --steps 6000 --batch-size 32 --samples 16 \
  --eval-every 500 --checkpoint-every 500 --log-every 25 \
  --output data/runs/unconditional-continuation \
  --resume checkpoints/unconditional-32x32-step5000/checkpoint.pt
```

See the [training report](../../docs/training.md) for methodology and limitations. The samples retain blurred details; validation noise MSE is not an image-quality or generalization score.
