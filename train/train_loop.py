import math
import os
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from model.policy_value_net import PolicyValueNet
from train.augmentation import random_symmetry
from train.bucketer import BucketKey
from train.replay_buffer import ReplayBuffer, split_by_game

POLICY_WEIGHT = 1.0
VALUE_WEIGHT = 0.5


def _write_debug_log(path: str | None, content: str) -> None:
    """Helper method to write debug logs safely."""
    if path:
        try:
            with open(path, "a") as f:
                f.write(content)
        except Exception as e:
            print(f"[Debug Log Error] Could not write to {path}: {e}")


def build_optimizer(model: PolicyValueNet, config: Any) -> optim.Optimizer:
    """AdamW over the whole network.

    Weight decay applies to every convolution and linear weight (not to biases or
    BatchNorm parameters). It used to be set on the value head alone, through plain Adam,
    where it is folded into the adaptive step and had no measurable effect. The value head
    keeps its lower learning rate (``value_lr_scale``, default 0.3).
    """
    lr = config.learning_rate
    weight_decay = getattr(config, "weight_decay", 1e-4)
    value_lr_scale = getattr(config, "value_lr_scale", 0.3)

    value_ids = {
        id(p) for p in list(model.value_conv.parameters()) + list(model.value_fc.parameters())
    }
    groups: dict[tuple[bool, bool], list[torch.nn.Parameter]] = {}
    for param in model.parameters():
        if not param.requires_grad:
            continue
        is_value = id(param) in value_ids
        decays = param.ndim > 1
        groups.setdefault((is_value, decays), []).append(param)

    return torch.optim.AdamW(
        [
            {
                "params": params,
                "lr": lr * (value_lr_scale if is_value else 1.0),
                "weight_decay": weight_decay if decays else 0.0,
            }
            for (is_value, decays), params in sorted(groups.items())
        ]
    )


class AlphaZeroTrainer:
    """Trainer implementing the AlphaZero learning loop.

    How long it trains is set in one of two ways:

    - ``train_passes`` (preferred): an upper bound on how many times each training position
      is drawn on average. The loop evaluates every ``eval_every_passes`` passes; each such
      interval is one "epoch" below. Because it is defined relative to the buffer, two runs
      with different amounts of data reuse their data equally.
    - ``epochs`` x ``steps_per_epoch`` (older configs): a fixed number of steps whatever the
      buffer size, which meant a small buffer was reused far more than a large one.

    After every interval it measures policy and value loss on games held out of training
    and keeps the best checkpoint by that. With ``early_stop_patience`` set it stops once
    the held-out loss has not improved for that many intervals, and with
    ``restore_best_at_end`` the saved "last" checkpoint is the best one rather than the
    final, possibly overfitted, weights.
    """

    def __init__(
        self,
        model: PolicyValueNet,
        optimizer: optim.Optimizer,
        replay_buffer: ReplayBuffer,
        config: Any,
        config_hash: str | None = None,  # Added config_hash
        device: str = "cpu",
        best_selection_loss: float = float("inf"),
        save_paths: dict[str, Path] | None = None,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.config = config
        self.config_hash = config_hash  # Store the hash
        self.device = device
        self.batch_size = config.batch_size
        self.save_paths = save_paths if save_paths else {}
        seed = getattr(config, "seed", 0)

        self.policy_loss_fn = nn.KLDivLoss(reduction="batchmean")
        self.value_loss_fn = nn.SmoothL1Loss(beta=1.0)
        self.best_selection_loss = best_selection_loss
        self.best_epoch = 0
        self.history: list[dict] = []

        # Hold out whole games for checkpoint selection and early stopping. Auto-skips for
        # small buffers (tests, tiny buffers) where a split would leave too little to train
        # or evaluate on meaningfully. Buffers without game ids fall back to holding out
        # individual positions, which makes the held-out numbers optimistic.
        holdout_frac = getattr(config, "holdout_frac", 0.1)
        self.holdout_samples: list[tuple[torch.Tensor, torch.Tensor, float]] = []
        self.holdout_kind = "none"
        min_buffer_for_holdout = max(200, self.batch_size * 4)
        if holdout_frac > 0 and len(replay_buffer) >= min_buffer_for_holdout:
            self.replay_buffer, self.holdout_samples, self.holdout_kind = split_by_game(
                replay_buffer, holdout_frac, seed
            )
            print(
                f"[Trainer] Held out {len(self.holdout_samples)} samples "
                f"(split by {self.holdout_kind}); training on the remaining "
                f"{len(self.replay_buffer)}."
            )
            if self.holdout_kind == "sample":
                print(
                    "[Trainer] WARNING: this buffer has no game ids, so the hold-out set "
                    "shares games with the training set and its losses are optimistic."
                )
        else:
            self.replay_buffer = replay_buffer

        # A fixed slice of the training data, scored the same way as the hold-out set
        # (eval mode, no augmentation), so the two can be compared like for like.
        self.train_eval_samples: list[tuple[torch.Tensor, torch.Tensor, float]] = []
        if self.holdout_samples:
            n = min(len(self.holdout_samples), len(self.replay_buffer))
            self.train_eval_samples = random.Random(seed).sample(self.replay_buffer.buffer, n)

        # Training length
        n_train = max(1, len(self.replay_buffer))
        train_passes = getattr(config, "train_passes", None)
        if train_passes is not None:
            eval_every_passes = getattr(config, "eval_every_passes", 0.5)
            self.steps_per_epoch = max(1, math.ceil(eval_every_passes * n_train / self.batch_size))
            self.epochs = max(1, math.ceil(train_passes / eval_every_passes))
        else:
            self.epochs = config.epochs
            self.steps_per_epoch = config.steps_per_epoch
        self.passes_per_epoch = self.steps_per_epoch * self.batch_size / n_train
        self.early_stop_patience = getattr(config, "early_stop_patience", None)
        self.restore_best_at_end = getattr(config, "restore_best_at_end", False)

        # A fresh random board symmetry every time a sample is drawn
        self.augment_symmetries = getattr(config, "augment_symmetries", True)
        self._augment_rng = random.Random(seed)

        self.eval_every = getattr(config, "eval_every", 5)
        self.target_win_rate = getattr(config, "target_win_rate", 0.8)
        self.eval_num_games = getattr(config, "eval_num_games", 20)
        self.eval_num_simulations = getattr(config, "eval_num_simulations", 100)

        print(
            f"[Trainer Initialized] up to {self.epochs} intervals of {self.steps_per_epoch} "
            f"steps ({self.passes_per_epoch:.2f} passes each, "
            f"{self.epochs * self.passes_per_epoch:.1f} passes at most); "
            f"early-stop patience = {self.early_stop_patience}; "
            f"symmetry augmentation = {self.augment_symmetries}."
        )

        self.writer = SummaryWriter(
            log_dir=getattr(config, "tensorboard_log_dir", os.path.join("logs", "train"))
        )

        if getattr(config, "use_stratified_sampler", False):
            from train.stratified_sampler import TARGET_MIX, StratifiedBatchSampler

            self.sampler = StratifiedBatchSampler(
                samples_fn=lambda: self.replay_buffer.buffer,
                target_mix=TARGET_MIX,
                refresh_every=max(1, self.steps_per_epoch // 2),
            )
        else:
            self.sampler = None

    def compute_loss(
        self,
        policy_logits: torch.Tensor,
        target_policy: torch.Tensor,
        value_pred: torch.Tensor,
        target_value: torch.Tensor,
    ) -> tuple[torch.Tensor, float, float]:
        target_policy = target_policy.to(torch.float32)
        target_value = target_value.view(-1).to(torch.float32)

        log_probs = F.log_softmax(policy_logits, dim=1)
        policy_loss = self.policy_loss_fn(log_probs, target_policy)
        value_loss = self.value_loss_fn(value_pred.view(-1), target_value)

        total_loss = policy_loss * POLICY_WEIGHT + value_loss * VALUE_WEIGHT

        return total_loss, policy_loss.item(), value_loss.item()

    def _draw_batch(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One training batch on the device, with a random board symmetry per sample."""
        if self.sampler is None:
            batch = random.sample(self.replay_buffer.buffer, self.batch_size)
        else:
            idxs = self.sampler.sample_indices(self.batch_size)
            batch = [self.replay_buffer.buffer[i] for i in idxs]

        if self.augment_symmetries:
            batch = [
                (*random_symmetry(state, policy, self._augment_rng), z)
                for state, policy, z in batch
            ]

        states, target_policies, target_values = zip(*batch, strict=True)
        action_size = self.model.policy_fc.out_features
        return (
            torch.stack(states).to(self.device),
            torch.stack(target_policies).to(torch.float32).view(-1, action_size).to(self.device),
            torch.tensor(target_values, dtype=torch.float32, device=self.device),
        )

    def evaluate_split(
        self, samples: list[tuple[torch.Tensor, torch.Tensor, float]]
    ) -> dict[str, float] | None:
        """Policy, value and combined loss on ``samples`` in eval mode. None if empty.

        Also reports ``value_sign_acc``: over decisive positions, how often the value head
        is on the right side of zero. It is the easiest number to read for whether the head
        has learned anything that transfers - 0.5 is a coin flip, whatever the loss says.
        """
        if not samples:
            return None

        was_training = self.model.training
        self.model.eval()
        action_size = self.model.policy_fc.out_features
        policy_total, value_total = 0.0, 0.0
        sign_right, decisive = 0, 0
        n = len(samples)
        chunk = 256
        with torch.no_grad():
            for i in range(0, n, chunk):
                batch = samples[i : i + chunk]
                states, target_policies, target_values = zip(*batch, strict=True)
                states = torch.stack(states).to(self.device)
                target_policies = (
                    torch.stack(target_policies)
                    .to(torch.float32)
                    .view(-1, action_size)
                    .to(self.device)
                )
                target_values = torch.tensor(target_values, dtype=torch.float32, device=self.device)
                logits, value_pred = self.model(states)
                log_probs = F.log_softmax(logits, dim=1)
                policy_total += self.policy_loss_fn(log_probs, target_policies).item() * len(batch)
                value_total += self.value_loss_fn(value_pred.view(-1), target_values).item() * len(
                    batch
                )
                is_decisive = target_values != 0
                decisive += int(is_decisive.sum())
                sign_right += int(
                    (torch.sign(value_pred.view(-1)) == torch.sign(target_values))[
                        is_decisive
                    ].sum()
                )
        if was_training:
            self.model.train()

        policy, value = policy_total / n, value_total / n
        return {
            "policy": policy,
            "value": value,
            "total": POLICY_WEIGHT * policy + VALUE_WEIGHT * value,
            "value_sign_acc": sign_right / decisive if decisive else None,
        }

    def train(
        self, debug: bool = False, on_epoch_end: Callable[[dict], None] | None = None
    ) -> tuple[int | None, float]:
        """Run training. ``on_epoch_end`` is called with each interval's record (see
        ``self.history``) after its checkpoint has been saved."""
        self.model.train()

        loss_log_path = os.path.join("checkpoints", "train_loss_summary.log") if debug else None
        stats_log_path = os.path.join("checkpoints", "value_pred_stats.log") if debug else None
        grad_log_path = os.path.join("checkpoints", "gradient_debug.log") if debug else None
        value_debug_path = os.path.join("checkpoints", "value_pred_debug.log") if debug else None

        epochs_since_best = 0
        last_epoch = 0

        for epoch in range(1, self.epochs + 1):
            last_epoch = epoch
            epoch_policy_loss = 0.0
            epoch_value_loss = 0.0
            value_preds_this_epoch = []

            if self.sampler is not None:
                self.sampler.begin_epoch()

            for step in range(self.steps_per_epoch):
                states, target_policies, target_values = self._draw_batch()

                self.optimizer.zero_grad()
                logits, value_pred = self.model(states)

                if debug:
                    with torch.no_grad():
                        value_mean = value_pred.mean().item()
                        value_std = value_pred.std().item()
                        value_preds_this_epoch.append((value_mean, value_std))

                    _write_debug_log(
                        value_debug_path,
                        f"\nEpoch {epoch}, Step {step}:\n"
                        + "".join(
                            f"  z: {target}, v: {float(pred):.4f}\n"
                            for pred, target in zip(
                                value_pred.detach().cpu().view(-1).tolist()[:8],
                                target_values.detach().cpu().tolist()[:8],
                                strict=True,
                            )
                        ),
                    )

                loss, p_loss, v_loss = self.compute_loss(
                    logits, target_policies, value_pred, target_values
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

                if debug:
                    _write_debug_log(
                        grad_log_path,
                        f"\nEpoch {epoch}, Step {step}:\n"
                        + "".join(
                            f"[{('Value' if 'value' in name else 'Policy')}] {name}: "
                            f"{param.grad.norm().item():.6f}\n"
                            for name, param in self.model.named_parameters()
                            if param.grad is not None
                        ),
                    )

                self.optimizer.step()
                epoch_policy_loss += p_loss
                epoch_value_loss += v_loss

            avg_p_loss = epoch_policy_loss / self.steps_per_epoch
            avg_v_loss = epoch_value_loss / self.steps_per_epoch
            passes = epoch * self.passes_per_epoch

            if debug:
                _write_debug_log(
                    loss_log_path,
                    f"Epoch {epoch}: Policy Loss = {avg_p_loss:.4f}, Value Loss = "
                    f"{avg_v_loss:.4f}\n",
                )

                mean_of_means = sum(x[0] for x in value_preds_this_epoch) / len(
                    value_preds_this_epoch
                )
                mean_of_stds = sum(x[1] for x in value_preds_this_epoch) / len(
                    value_preds_this_epoch
                )
                _write_debug_log(
                    stats_log_path,
                    f"Epoch {epoch}: value_pred mean = {mean_of_means:.4f}, std = "
                    f"{mean_of_stds:.4f}\n",
                )

            print(
                f"Epoch {epoch} ({passes:.2f} passes): "
                f"Policy Loss = {avg_p_loss:.4f}, Value Loss = {avg_v_loss:.4f}"
            )

            if self.sampler is not None:
                total_examples = self.batch_size * self.steps_per_epoch
                target_mix = self.sampler.target_mix

                requested_counts = {
                    k: int(round(v * total_examples)) for k, v in target_mix.items()
                }
                realized_counts = self.sampler.end_epoch_report()

                for k in target_mix.keys():
                    requested_counts.setdefault(k, 0)
                    realized_counts.setdefault(k, 0)

                req_frac = {k: requested_counts[k] / max(1, total_examples) for k in target_mix}
                rel_frac = {k: realized_counts[k] / max(1, total_examples) for k in target_mix}
                l1_gap = sum(abs(req_frac[k] - rel_frac[k]) for k in target_mix)

                if getattr(self.config, "report_sampler_mix", False):
                    phases = ["early", "mid", "late"]
                    outcomes = ["win", "draw", "loss"]

                    print("\n[Sampler epoch mix] requested vs realized (counts)")
                    print("bucket".ljust(18) + "req".rjust(8) + "real".rjust(8))
                    for o in outcomes:
                        for p in phases:
                            k = BucketKey(o, p)
                            print(
                                f"{o}:{p}".ljust(18)
                                + f"{requested_counts[k]:8d}{realized_counts[k]:8d}"
                            )
                    print(f"[Sampler] L1 gap (fractions): {l1_gap:.3f}\n")

            self.save_checkpoint(epoch=epoch, label="latest")

            # Held-out games, and a same-sized slice of the training data scored the same
            # way. The difference between the two is the generalisation gap.
            holdout = self.evaluate_split(self.holdout_samples)
            train_eval = self.evaluate_split(self.train_eval_samples)
            if holdout is not None:
                selection_loss = holdout["total"]
                gap = holdout["total"] - train_eval["total"]
                print(
                    f"  Held-out ({self.holdout_kind} split): policy {holdout['policy']:.4f}, "
                    f"value {holdout['value']:.4f}, total {holdout['total']:.4f} | "
                    f"same metric on training data: {train_eval['total']:.4f} | gap {gap:+.4f}"
                )
                if holdout["value_sign_acc"] is not None:
                    print(
                        f"  Value head on the right side of zero: "
                        f"{holdout['value_sign_acc']:.0%} of held-out positions, "
                        f"{train_eval['value_sign_acc']:.0%} of training positions"
                    )
                self.writer.add_scalar("Loss/Policy_Holdout", holdout["policy"], epoch)
                self.writer.add_scalar("Loss/Value_Holdout", holdout["value"], epoch)
                self.writer.add_scalar("Loss/Total_Holdout", holdout["total"], epoch)
                self.writer.add_scalar("Loss/Generalisation_Gap", gap, epoch)
            else:
                # No hold-out set (tiny buffer): fall back to the running training loss.
                selection_loss = POLICY_WEIGHT * avg_p_loss + VALUE_WEIGHT * avg_v_loss

            improved = selection_loss < self.best_selection_loss
            if improved:
                self.best_selection_loss = selection_loss
                self.best_epoch = epoch
                epochs_since_best = 0
                self.save_checkpoint(epoch=epoch, label="best", best_selection_loss=selection_loss)
                label = "held-out loss" if holdout is not None else "training loss"
                print(f"Best model updated ({label} = {selection_loss:.4f}) → saved as best")
            else:
                epochs_since_best += 1

            self.writer.add_scalar("Loss/Policy", avg_p_loss, epoch)
            self.writer.add_scalar("Loss/Value", avg_v_loss, epoch)

            record = {
                "epoch": epoch,
                "steps": epoch * self.steps_per_epoch,
                "passes": passes,
                "train_policy_loss": avg_p_loss,
                "train_value_loss": avg_v_loss,
                "train_eval": train_eval,
                "holdout": holdout,
                "holdout_kind": self.holdout_kind,
                "selection_loss": selection_loss,
                "is_best": improved,
            }
            self.history.append(record)
            if on_epoch_end is not None:
                on_epoch_end(record)

            if epoch % self.eval_every == 0:
                from cli.eval.eval import evaluate_model_vs_pure_mcts

                win_rate = evaluate_model_vs_pure_mcts(
                    model=self.model,
                    device=self.device,
                    config=self.config,
                    num_games=self.eval_num_games,
                    board_size=8,
                    writer=self.writer,
                    global_step=epoch,
                )

                print(f"[Eval] Win Rate vs Pure MCTS after Epoch {epoch}: {win_rate:.2f}")

                if win_rate >= self.target_win_rate:
                    print(f"Early stopping: Target win rate {self.target_win_rate:.2f} achieved!")
                    break

            if (
                self.early_stop_patience is not None
                and holdout is not None
                and epochs_since_best >= self.early_stop_patience
            ):
                print(
                    f"Early stopping at epoch {epoch} ({passes:.2f} passes): held-out loss has "
                    f"not improved for {epochs_since_best} intervals."
                )
                break

        if self.restore_best_at_end and self.best_epoch and self.best_epoch != last_epoch:
            self._restore_best_as_last()

        print(
            f"\nTraining complete. Best selection loss = {self.best_selection_loss:.4f} "
            f"at epoch {self.best_epoch} ({self.best_epoch * self.passes_per_epoch:.2f} passes)"
        )
        self.writer.close()
        return self.best_epoch, self.best_selection_loss

    def _restore_best_as_last(self) -> None:
        """Make the best checkpoint the one training hands on.

        "last" is what the next cycle's self-play loads and what the arena evaluates. By the
        time training stops it has run past its best point, so without this the model that
        gets used is the one early stopping was meant to avoid.
        """
        best_path = self.save_paths.get("model_best")
        if not best_path or not os.path.exists(best_path):
            return
        checkpoint = torch.load(best_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.save_checkpoint(epoch=self.best_epoch, label="latest")
        print(f"Restored the best weights (epoch {self.best_epoch}) and saved them as last.")

    def save_checkpoint(
        self,
        epoch: int,
        label: str = "latest",
        best_selection_loss: float | None = None,
    ):
        ckpt = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epoch": epoch,
        }
        if best_selection_loss is not None:
            ckpt["best_selection_loss"] = best_selection_loss
        if self.config_hash:
            ckpt["config_hash"] = self.config_hash  # Add hash to checkpoint

        if self.save_paths:
            if label == "best":
                torch.save(ckpt, str(self.save_paths["model_best"]))
            else:
                torch.save(ckpt, str(self.save_paths["model_last"]))
        else:
            torch.save(ckpt, f"checkpoints/policy_value_net_{label}.pth")


def run_training(
    model: PolicyValueNet,
    optimizer: optim.Optimizer,
    buffer: ReplayBuffer,
    config: Any,
    config_hash: str | None = None,  # Added config_hash
    best_selection_loss: float = float("inf"),
    debug: bool = False,
    save_paths: dict[str, Path] | None = None,
) -> tuple[int | None, float]:
    """Utility to create a  and start training."""

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    trainer = AlphaZeroTrainer(
        model,
        optimizer,
        buffer,
        config,
        config_hash,
        device,
        best_selection_loss,
        save_paths=save_paths,
    )
    return trainer.train(debug=debug)
