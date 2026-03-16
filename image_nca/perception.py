# image_nca/perception.py
import torch
import torch.nn as nn
import torch.nn.functional as F


def _sobel_kernels(angle: float | torch.Tensor = 0.0):
    """Return (sobel_x, sobel_y) 3x3 kernels, optionally rotated by angle (radians)."""
    sx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8.0
    sy = sx.T.clone()
    if isinstance(angle, (int, float)) and angle == 0.0:
        return sx, sy
    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)
    sx_rot = cos_a * sx - sin_a * sy
    sy_rot = sin_a * sx + cos_a * sy
    return sx_rot, sy_rot


class Perception(nn.Module):
    """Depthwise perception: [B, C, H, W] -> [B, 3C, H, W] (identity + sobel_x + sobel_y)."""

    def __init__(self, channel_n: int = 16, rotate: bool = False):
        super().__init__()
        self.channel_n = channel_n
        self.rotate = rotate
        if rotate:
            self.angle = nn.Parameter(torch.zeros(1))
        else:
            self.register_buffer("angle", torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C = self.channel_n
        sx, sy = _sobel_kernels(self.angle if self.rotate else 0.0)
        # build depthwise conv weights: [C, 1, 3, 3]
        sx = sx.to(x.device).view(1, 1, 3, 3).expand(C, 1, 3, 3)
        sy = sy.to(x.device).view(1, 1, 3, 3).expand(C, 1, 3, 3)
        grad_x = F.conv2d(x, sx, padding=1, groups=C)
        grad_y = F.conv2d(x, sy, padding=1, groups=C)
        return torch.cat([x, grad_x, grad_y], dim=1)  # [B, 3C, H, W]
