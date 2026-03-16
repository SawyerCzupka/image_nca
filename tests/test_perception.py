# tests/test_perception.py
import torch
from image_nca.perception import Perception

B, C, H, W = 2, 16, 72, 72


def test_output_shape_fixed():
    p = Perception(channel_n=C, rotate=False)
    x = torch.randn(B, C, H, W)
    out = p(x)
    assert out.shape == (B, C * 3, H, W)  # identity + sobel_x + sobel_y


def test_output_shape_rotating():
    p = Perception(channel_n=C, rotate=True)
    x = torch.randn(B, C, H, W)
    out = p(x)
    assert out.shape == (B, C * 3, H, W)


def test_fixed_has_no_learnable_params():
    p = Perception(channel_n=C, rotate=False)
    assert len(list(p.parameters())) == 0 or \
           all(not param.requires_grad for param in p.parameters())


def test_rotating_has_learnable_angle():
    p = Perception(channel_n=C, rotate=True)
    params = list(p.parameters())
    assert len(params) == 1  # just the angle
    assert params[0].requires_grad


def test_rotating_angle_changes_output():
    p = Perception(channel_n=C, rotate=True)
    x = torch.randn(1, C, H, W)
    out1 = p(x).detach().clone()
    with torch.no_grad():
        p.angle.fill_(1.0)
    out2 = p(x).detach().clone()
    assert not torch.allclose(out1, out2)
