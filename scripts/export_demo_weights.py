"""
Copy a few checkpoints into demo/weights/ with only the network's weights in them.

A training checkpoint also holds the optimizer state, which the demo page has no use for and
which makes the file about three times larger. This writes files small enough to keep in the
repository, so the page runs from a fresh clone. The weights themselves are copied unchanged.

Usage (from the project root):
  uv run python scripts/export_demo_weights.py MODELS_DIR \\
      [--cycles 201,204,208] [--out demo/weights]

The cycle numbers are the ones in the file names: 204 is seed 2, cycle 4.
"""

import argparse
import os

import torch


def export(source: str, destination: str) -> int:
    """Write ``destination`` with only the model weights of ``source``; return its size."""
    checkpoint = torch.load(source, map_location="cpu")
    torch.save({"model_state_dict": checkpoint["model_state_dict"]}, destination)
    return os.path.getsize(destination)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("models_dir")
    ap.add_argument("--cycles", default="201,204,208")
    ap.add_argument("--out", default="demo/weights")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for number in args.cycles.split(","):
        name = f"c1_cycle{int(number)}_last.pth"
        size = export(os.path.join(args.models_dir, name), os.path.join(args.out, name))
        print(f"{name}: {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
