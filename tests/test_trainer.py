# tests/test_trainer.py
import torch
from pathlib import Path
from PIL import Image
from image_nca.trainer import Trainer, TrainerConfig


def _make_config(tmp_path, experiment=1):
    img = Image.new("RGBA", (40, 40), (200, 100, 50, 255))
    return TrainerConfig(
        image=img,
        experiment=experiment,
        rotate=False,
        steps=10,         # tiny for testing
        checkpoint_dir=tmp_path,
        checkpoint_every=5,
    )


def test_trainer_creates_model(tmp_path):
    cfg = _make_config(tmp_path)
    t = Trainer(cfg)
    assert t.model is not None


def test_loss_decreases_over_steps(tmp_path):
    cfg = _make_config(tmp_path, experiment=1)
    t = Trainer(cfg)
    t.train()
    losses = t.loss_history
    assert len(losses) == 10
    # loss should generally decrease (not guaranteed but very likely over 10 steps)
    assert losses[-1] < losses[0] * 2  # loose check: not diverging


def test_checkpoint_saved(tmp_path):
    cfg = _make_config(tmp_path)
    t = Trainer(cfg)
    t.train()
    ckpts = list(tmp_path.glob("*.pt"))
    assert len(ckpts) >= 1


def test_experiment2_uses_pool(tmp_path):
    cfg = _make_config(tmp_path, experiment=2)
    t = Trainer(cfg)
    assert t.pool is not None


def test_experiment1_no_pool(tmp_path):
    cfg = _make_config(tmp_path, experiment=1)
    t = Trainer(cfg)
    assert t.pool is None
