"""Find the checkpoints the demo can show and what was measured about them."""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import torch

from mcts.evaluators import NeuralEvaluator
from model.policy_value_net import PolicyValueNet

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_ENV = "GOMOKU_DEMO_MODELS"
# Three checkpoints kept in the repository, weights only, so the page runs from a fresh
# clone: seed 2 at cycles 1, 4 and 8 (scripts/export_demo_weights.py).
BUNDLED_WEIGHTS = Path(__file__).resolve().parent / "weights"
# Where checkpoints are looked for when GOMOKU_DEMO_MODELS is not set, in this order. A full
# local set of checkpoints comes first; the bundled three are the fallback.
DEFAULT_MODEL_DIRS = (
    PROJECT_ROOT / "checkpoints" / "server_baseline_2026-11-21" / "models",
    PROJECT_ROOT / "checkpoints" / "models",
    BUNDLED_WEIGHTS,
)
CARD_PATH = Path(__file__).resolve().parent / "model_card.json"
CHECKPOINT_PATTERN = re.compile(r"cycle(\d+)_last\.pth$")


@dataclass(frozen=True)
class ModelInfo:
    """One checkpoint: ``c1_cycle207_last.pth`` is seed 2, cycle 7, named ``s2c7``."""

    name: str
    seed: int
    cycle: int
    path: Path


def models_dir() -> Path:
    """The folder checkpoints are read from (it may not exist)."""
    configured = os.environ.get(MODELS_ENV)
    if configured:
        return Path(configured).expanduser()
    for candidate in DEFAULT_MODEL_DIRS:
        if find_models(candidate):
            return candidate
    return DEFAULT_MODEL_DIRS[0]


def find_models(directory: Path) -> list[ModelInfo]:
    """Every ``*cycle{N}_last.pth`` in ``directory``, ordered by seed then cycle."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    found = []
    for path in directory.iterdir():
        match = CHECKPOINT_PATTERN.search(path.name)
        if match:
            number = int(match.group(1))
            seed, cycle = number // 100, number % 100
            found.append(ModelInfo(f"s{seed}c{cycle}", seed, cycle, path))
    return sorted(found, key=lambda m: (m.seed, m.cycle))


def load_evaluator(path: Path) -> NeuralEvaluator:
    """The network in ``path``, ready to evaluate positions on the CPU."""
    checkpoint = torch.load(path, map_location="cpu")
    model = PolicyValueNet(board_size=8)
    model.load_state_dict(checkpoint["model_state_dict"])
    return NeuralEvaluator(model, device="cpu")


def load_card(path: Path = CARD_PATH) -> dict:
    """Ratings and value-head measures per model (see scripts/build_demo_model_card.py)."""
    if not Path(path).is_file():
        return {"source": {}, "anchors": {}, "models": {}}
    with open(path) as f:
        return json.load(f)


def training_stages(models: list[ModelInfo], seed: int, count: int = 3) -> list[ModelInfo]:
    """``count`` checkpoints of one seed spread from its first to its last cycle."""
    of_seed = [m for m in models if m.seed == seed]
    if len(of_seed) <= count:
        return of_seed
    last = len(of_seed) - 1
    picks = sorted({i * last // (count - 1) for i in range(count)})
    return [of_seed[i] for i in picks]
