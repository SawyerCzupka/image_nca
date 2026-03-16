# image_nca/utils.py
from pathlib import Path
import torch
import numpy as np
from PIL import Image

TARGET_SIZE = 40
PADDING = 16
GRID = TARGET_SIZE + 2 * PADDING  # 72
CHANNEL_N = 16


def load_target(img: Image.Image) -> torch.Tensor:
    """Resize image to TARGET_SIZE×TARGET_SIZE, pad to GRID×GRID.
    Returns float tensor [1, 4, GRID, GRID] in [0, 1]."""
    img = img.convert("RGBA").resize((TARGET_SIZE, TARGET_SIZE), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0  # [H, W, 4]
    # premultiply alpha
    arr[..., :3] *= arr[..., 3:4]
    # pad
    pad = PADDING
    padded = np.zeros((GRID, GRID, 4), dtype=np.float32)
    padded[pad:pad + TARGET_SIZE, pad:pad + TARGET_SIZE] = arr
    t = torch.from_numpy(padded).permute(2, 0, 1).unsqueeze(0)  # [1, 4, GRID, GRID]
    return t


def load_target_from_path(path: str | Path) -> torch.Tensor:
    return load_target(Image.open(path))


def make_seed(batch_size: int = 1, channel_n: int = CHANNEL_N) -> torch.Tensor:
    """Single alive cell at center, all others dead."""
    state = torch.zeros(batch_size, channel_n, GRID, GRID)
    cx, cy = GRID // 2, GRID // 2
    state[:, 3, cx, cy] = 1.0  # alpha=1 at center
    return state


def rgba_loss(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L2 loss on RGBA channels. output: [B, 16, H, W], target: [1, 4, H, W]."""
    return ((output[:, :4] - target) ** 2).mean()


def normalize_grads(params) -> None:
    """Per-variable L2 gradient normalization as used in the paper."""
    for p in params:
        if p.grad is not None:
            p.grad.data = p.grad.data / (p.grad.data.norm() + 1e-8)
