# train.py
"""CLI for training a Growing NCA model.

Usage:
    python train.py                          # default lizard, experiment 1
    python train.py --image my_img.png --experiment 3 --rotate
"""
import argparse
from pathlib import Path
from PIL import Image
from image_nca.trainer import Trainer, TrainerConfig, TOTAL_STEPS


def main():
    parser = argparse.ArgumentParser(description="Train a Growing Neural Cellular Automaton")
    parser.add_argument("--image", type=Path, default=Path("targets/lizard.png"),
                        help="Path to target image (any format PIL supports)")
    parser.add_argument("--experiment", type=int, choices=[1, 2, 3], default=1,
                        help="1=growth, 2=+persistence, 3=+regeneration")
    parser.add_argument("--rotate", action="store_true",
                        help="Enable rotation-invariant perception (experiment 4 mode)")
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--checkpoint-every", type=int, default=100)
    args = parser.parse_args()

    img = Image.open(args.image)
    cfg = TrainerConfig(
        image=img,
        experiment=args.experiment,
        rotate=args.rotate,
        steps=args.steps,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_every=args.checkpoint_every,
    )
    trainer = Trainer(cfg)
    print(f"Training experiment {args.experiment} for {args.steps} steps...")
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\nTraining interrupted.")
    print(f"Final loss: {trainer.loss_history[-1]:.4f}")


if __name__ == "__main__":
    main()
