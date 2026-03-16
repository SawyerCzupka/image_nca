# tests/test_utils.py
import torch
import numpy as np
from PIL import Image
from image_nca.utils import load_target, make_seed, rgba_loss, normalize_grads

TARGET_SIZE = 40
PADDING = 16
GRID = TARGET_SIZE + 2 * PADDING  # 72


def test_load_target_shape():
    img = Image.new("RGBA", (100, 80), (255, 0, 0, 255))
    t = load_target(img)
    assert t.shape == (1, 4, GRID, GRID)


def test_load_target_range():
    img = Image.new("RGBA", (40, 40), (255, 128, 0, 255))
    t = load_target(img)
    assert t.min() >= 0.0 and t.max() <= 1.0


def test_make_seed_shape():
    seed = make_seed(batch_size=4)
    assert seed.shape == (4, 16, GRID, GRID)


def test_make_seed_dead_except_center():
    seed = make_seed(batch_size=1)
    # all alpha zero except center
    alpha = seed[0, 3]
    cx, cy = GRID // 2, GRID // 2
    assert alpha[cx, cy].item() == 1.0
    assert alpha[0, 0].item() == 0.0


def test_rgba_loss_zero_for_perfect():
    target = torch.rand(1, 4, GRID, GRID)
    loss = rgba_loss(target, target)
    assert loss.item() < 1e-6


def test_rgba_loss_positive():
    a = torch.zeros(1, 4, GRID, GRID)
    b = torch.ones(1, 4, GRID, GRID)
    loss = rgba_loss(a, b)
    assert loss.item() > 0


def test_normalize_grads_unit_norm():
    params = [torch.nn.Parameter(torch.randn(10, 10))]
    params[0].grad = torch.ones(10, 10)
    normalize_grads(params)
    norm = params[0].grad.norm()
    assert abs(norm.item() - 1.0) < 1e-5
