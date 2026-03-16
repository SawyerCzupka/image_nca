# tests/test_model.py
import torch
from image_nca.model import NCA
from image_nca.utils import make_seed

B, H, W = 2, 72, 72


def test_output_shape():
    model = NCA()
    x = make_seed(B)
    out = model(x)
    assert out.shape == (B, 16, H, W)


def test_zero_init_output_does_nothing_before_training():
    """Fresh model has zero-init output layer, so state change should be zero
    (before stochastic mask noise — use fire_rate=1 to disable randomness)."""
    model = NCA(fire_rate=1.0)
    # zero out final layer weights to confirm zero-init
    with torch.no_grad():
        model.fc2.weight.zero_()
        model.fc2.bias.zero_()
    x = make_seed(1)
    out = model(x)
    # state should not change (delta=0, alive mask may still zero dead cells)
    assert torch.allclose(out, x, atol=1e-6)


def test_dead_cells_stay_dead():
    """Cells with no living neighbors must be zeroed by alive mask."""
    model = NCA(fire_rate=1.0)
    # all-zero state: no alive cells anywhere
    x = torch.zeros(1, 16, H, W)
    out = model(x)
    assert out.abs().max().item() < 1e-6


def test_fire_rate_zero_no_update():
    """fire_rate=0 means no cells ever update."""
    model = NCA(fire_rate=0.0)
    x = make_seed(1)
    out = model(x)
    # alive mask may zero some cells, but no stochastic updates applied
    assert torch.allclose(out, x * (model._alive_mask(x).float()), atol=1e-6)


def test_gradient_flows():
    model = NCA()
    x = make_seed(2)
    for _ in range(4):
        x = model(x)
    loss = x[:, :4].mean()
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None
