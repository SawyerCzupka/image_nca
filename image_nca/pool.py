# image_nca/pool.py
import torch


class SamplePool:
    """Stores a pool of NCA states for persistent/regeneration training."""

    def __init__(self, pool_size: int, seed: torch.Tensor):
        # seed: [1, C, H, W]
        self.pool_size = pool_size
        self.seed = seed.squeeze(0)  # [C, H, W]
        # initialize all pool entries to seed
        self.states = seed.expand(pool_size, -1, -1, -1).clone()

    def sample(self, batch_size: int):
        """Sample random batch from pool. Returns (states, indices)."""
        indices = torch.randperm(self.pool_size)[:batch_size]
        return self.states[indices].clone(), indices

    def commit(self, states: torch.Tensor, indices: torch.Tensor) -> None:
        """Write updated states back to pool."""
        self.states[indices] = states.detach()

    def reseed_worst(
        self,
        states: torch.Tensor,
        indices: torch.Tensor,
        losses: torch.Tensor,
        seed: torch.Tensor,
    ) -> torch.Tensor:
        """Replace the highest-loss sample with a fresh seed. Returns modified states."""
        worst = losses.argmax().item()
        states = states.clone()
        states[worst] = seed.squeeze(0).clone()
        self.states[indices[worst]] = seed.squeeze(0).clone()
        return states
