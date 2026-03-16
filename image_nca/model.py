# image_nca/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from image_nca.perception import Perception

CHANNEL_N = 16
HIDDEN_N = 128


class NCA(nn.Module):
    def __init__(self, channel_n: int = CHANNEL_N, fire_rate: float = 0.5, rotate: bool = False):
        super().__init__()
        self.channel_n = channel_n
        self.fire_rate = fire_rate
        self.perception = Perception(channel_n, rotate=rotate)
        self.fc1 = nn.Linear(channel_n * 3, HIDDEN_N)
        self.fc2 = nn.Linear(HIDDEN_N, channel_n)
        # zero-initialize output layer so model starts as identity
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def _alive_mask(self, state: torch.Tensor) -> torch.Tensor:
        """True where a cell has at least one living neighbor (alpha > 0.1)."""
        alpha = state[:, 3:4]
        return F.max_pool2d(alpha, kernel_size=3, stride=1, padding=1) > 0.1

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        B, C, H, W = state.shape
        pre_alive = self._alive_mask(state)
        # perceive: [B, 3C, H, W]
        perceived = self.perception(state)
        # reshape for linear layers: [B*H*W, 3C]
        perceived = perceived.permute(0, 2, 3, 1).reshape(-1, C * 3)
        # update: [B*H*W, C]
        delta = self.fc2(F.relu(self.fc1(perceived)))
        delta = delta.reshape(B, H, W, C).permute(0, 3, 1, 2)
        # stochastic mask: random subset of cells get updated
        if self.fire_rate < 1.0:
            mask = (torch.rand(B, 1, H, W, device=state.device) < self.fire_rate).float()
        else:
            mask = torch.ones(B, 1, H, W, device=state.device)
        state = state + delta * mask
        # alive mask: cells that were dead before and have no living neighbors die
        post_alive = self._alive_mask(state)
        alive = pre_alive & post_alive
        state = state * alive.float()
        return state
