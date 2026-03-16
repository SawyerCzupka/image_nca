# image_nca/trainer.py
from dataclasses import dataclass, field
from pathlib import Path
import random
import torch
import torch.optim as optim
from PIL import Image
from image_nca.model import NCA
from image_nca.pool import SamplePool
from image_nca.utils import (
    load_target, make_seed, rgba_loss, normalize_grads,
    GRID, CHANNEL_N,
)

POOL_SIZE = 1024
BATCH_SIZE = 8
LR = 2e-3
LR_DECAY_STEP = 2000
LR_AFTER_DECAY = 2e-4
MIN_STEPS = 64
MAX_STEPS = 96
DAMAGE_N = 3           # samples damaged per batch in experiment 3
TOTAL_STEPS = 8001


@dataclass
class TrainerConfig:
    image: Image.Image
    experiment: int = 1          # 1, 2, or 3
    rotate: bool = False
    steps: int = TOTAL_STEPS
    checkpoint_dir: Path = Path("checkpoints")
    checkpoint_every: int = 100
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class Trainer:
    def __init__(self, cfg: TrainerConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.target = load_target(cfg.image).to(self.device)
        self.seed = make_seed(1).to(self.device)
        self.model = NCA(rotate=cfg.rotate).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=LR)
        self.scheduler = optim.lr_scheduler.MultiStepLR(
            self.optimizer, milestones=[LR_DECAY_STEP], gamma=LR_AFTER_DECAY / LR
        )
        self.pool = SamplePool(POOL_SIZE, self.seed) if cfg.experiment >= 2 else None
        self.loss_history: list[float] = []
        self._stop = False
        cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def stop(self):
        self._stop = True

    def _apply_damage(self, states: torch.Tensor) -> torch.Tensor:
        """Zero out a random circle in DAMAGE_N of the batch samples."""
        B = states.shape[0]
        damaged = states.clone()
        for i in range(min(DAMAGE_N, B)):
            r = random.uniform(0.1, 0.4) * GRID
            cx = random.randint(0, GRID - 1)
            cy = random.randint(0, GRID - 1)
            ys, xs = torch.meshgrid(
                torch.arange(GRID, device=self.device),
                torch.arange(GRID, device=self.device),
                indexing="ij",
            )
            mask = ((xs - cx) ** 2 + (ys - cy) ** 2) < r ** 2
            damaged[i, :, mask] = 0.0
        return damaged

    def _step(self, step_idx: int) -> float:
        n_steps = random.randint(MIN_STEPS, MAX_STEPS)
        if self.pool is not None:
            states, indices = self.pool.sample(BATCH_SIZE)
            states = states.to(self.device)
            if self.cfg.experiment >= 3:
                states = self._apply_damage(states)
            losses_pre = torch.stack([
                rgba_loss(states[i:i+1], self.target) for i in range(BATCH_SIZE)
            ])
            states = self.pool.reseed_worst(states, indices, losses_pre, self.seed)
        else:
            states = self.seed.expand(BATCH_SIZE, -1, -1, -1).clone()

        self.optimizer.zero_grad()
        for _ in range(n_steps):
            states = self.model(states)

        loss = rgba_loss(states, self.target)
        loss.backward()
        normalize_grads(list(self.model.parameters()))
        self.optimizer.step()
        self.scheduler.step()

        if self.pool is not None:
            self.pool.commit(states, indices)

        return loss.item()

    def train(self) -> None:
        for i in range(self.cfg.steps):
            if self._stop:
                break
            loss = self._step(i)
            self.loss_history.append(loss)
            if (i + 1) % self.cfg.checkpoint_every == 0 or i == self.cfg.steps - 1:
                self._save_checkpoint(i + 1, loss)

    def _save_checkpoint(self, step: int, loss: float) -> None:
        path = self.cfg.checkpoint_dir / f"step_{step:05d}_loss_{loss:.4f}.pt"
        torch.save({"step": step, "model": self.model.state_dict(), "loss": loss}, path)

    def load_checkpoint(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
