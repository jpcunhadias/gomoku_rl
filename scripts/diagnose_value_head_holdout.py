#!/usr/bin/env python3
"""
Value- and policy-head calibration diagnostic with a proper train/held-out split.

Every prior calibration check in this repo (debug/value_head_check.py, debug/policy_head_check.py)
evaluates on samples drawn from the same buffer the model trained on -- that conflates "memorized
this buffer" with "is actually calibrated/generalizes." This script splits a buffer 90/10, trains
fresh copies of the model (from a given starting checkpoint) with different optimizer configs on
the 90%, and reports value calibration (Brier/ECE/pre-tanh-saturation) and policy generalization
(KL to held-out targets, normalized entropy, top-1 agreement) on the untouched 10% for each -- a
genuine generalization comparison, not a training-set readout.

Usage:
  uv run python scripts/diagnose_value_head_holdout.py \
      --buffer checkpoints/buffers/replay_c1_cycle2.pkl \
      --init_checkpoint checkpoints/models/c1_cycle1_last.pth
"""

import argparse
import copy
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from model.policy_value_net import PolicyValueNet
from train.replay_buffer import ReplayBuffer, split_by_game


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_buffer(buffer: ReplayBuffer, holdout_frac: float, seed: int):
    """Hold out whole games when the buffer records them, individual positions otherwise."""
    train_buffer, holdout, kind = split_by_game(buffer, holdout_frac, seed)
    if kind != "game":
        print(
            "[WARN] this buffer has no game ids: the hold-out set shares games with the "
            "training set, so the held-out numbers below are optimistic."
        )
    return train_buffer, holdout


def make_optimizer(model: PolicyValueNet, lr: float, value_weight_decay: float, use_adamw: bool):
    value_params = list(model.value_conv.parameters()) + list(model.value_fc.parameters())
    value_param_ids = {id(p) for p in value_params}
    policy_params = [p for p in model.parameters() if id(p) not in value_param_ids]

    groups = [
        {"params": policy_params, "lr": lr},
        {"params": value_params, "lr": lr * 0.3, "weight_decay": value_weight_decay},
    ]
    opt_cls = torch.optim.AdamW if use_adamw else torch.optim.Adam
    return opt_cls(groups)


def train_one_config(
    init_state_dict,
    device,
    train_buffer,
    epochs,
    steps_per_epoch,
    batch_size,
    lr,
    value_weight_decay,
    use_adamw,
    seed,
):
    set_seeds(seed)
    model = PolicyValueNet(board_size=8).to(device)
    model.load_state_dict(copy.deepcopy(init_state_dict))
    model.train()

    optimizer = make_optimizer(model, lr, value_weight_decay, use_adamw)
    policy_loss_fn = nn.KLDivLoss(reduction="batchmean")
    value_loss_fn = nn.SmoothL1Loss(beta=1.0)

    for epoch in range(1, epochs + 1):
        ep_p, ep_v = 0.0, 0.0
        for _ in range(steps_per_epoch):
            states, target_policies, target_values = train_buffer.sample(batch_size)
            states = states.to(device)
            target_policies = target_policies.to(torch.float32).to(device)
            target_policies = target_policies.view(-1, model.policy_fc.out_features)
            target_values = target_values.to(torch.float32).to(device)

            optimizer.zero_grad()
            logits, value_pred = model(states)
            log_probs = F.log_softmax(logits, dim=1)
            p_loss = policy_loss_fn(log_probs, target_policies)
            v_loss = value_loss_fn(value_pred.view(-1), target_values)
            loss = p_loss * 1.0 + v_loss * 0.5
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_p += p_loss.item()
            ep_v += v_loss.item()
        print(
            f"  epoch {epoch:2d}: policy {ep_p / steps_per_epoch:.4f}  "
            f"value {ep_v / steps_per_epoch:.4f}"
        )
    return model


def brier_score(v_hat: np.ndarray, z: np.ndarray) -> float:
    return float(np.mean((v_hat - z) ** 2))


def scalar_ece(v_hat: np.ndarray, z: np.ndarray, num_bins: int = 10) -> float:
    bins = np.linspace(-1.0, 1.0, num_bins + 1)
    indices = np.digitize(v_hat, bins) - 1
    total = 0.0
    for b in range(num_bins):
        mask = indices == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        gap = abs(float(v_hat[mask].mean()) - float(z[mask].mean()))
        total += gap * (cnt / len(v_hat))
    return total


def policy_metrics_on_holdout(logits: torch.Tensor, target_policies: torch.Tensor) -> dict:
    """KL(net||target), normalized entropy of net's own distribution, and top-1 agreement,
    all restricted to legal moves (target_policies > 0, matching debug/policy_head_check.py's
    convention) -- mirrors that script's metrics, but on genuinely held-out data."""
    probs = F.softmax(logits, dim=1).detach().cpu().numpy()
    targets = target_policies.detach().cpu().numpy()
    eps = 1e-12

    kls, entropies, top1_matches = [], [], []
    for b in range(probs.shape[0]):
        legal_mask = targets[b] > eps
        m = int(legal_mask.sum())
        if m == 0:
            continue
        p_net = probs[b][legal_mask]
        p_net = p_net / max(p_net.sum(), eps)
        p_tgt = targets[b][legal_mask]
        p_tgt = p_tgt / max(p_tgt.sum(), eps)

        log_ratio = np.log(np.clip(p_tgt, eps, 1)) - np.log(np.clip(p_net, eps, 1))
        kls.append(float(np.sum(p_tgt * log_ratio)))

        if m > 1:
            h = float(-(np.clip(p_net, eps, 1) * np.log(np.clip(p_net, eps, 1))).sum())
            entropies.append(h / np.log(m))

        top1_matches.append(int(np.argmax(p_net) == np.argmax(p_tgt)))

    return {
        "kl_mean": float(np.mean(kls)) if kls else float("nan"),
        "kl_median": float(np.median(kls)) if kls else float("nan"),
        "entropy_median": float(np.median(entropies)) if entropies else float("nan"),
        "top1_agreement": float(np.mean(top1_matches)) if top1_matches else float("nan"),
    }


def evaluate_on_holdout(model, device, holdout):
    model.eval()
    states, target_policies, values = zip(*holdout, strict=True)
    states = torch.stack(states).to(device)
    target_policies_stacked = torch.stack(target_policies).to(torch.float32).to(device)
    target_policies_stacked = target_policies_stacked.view(-1, model.policy_fc.out_features)
    z = np.array(values, dtype=np.float32)

    pre = {}

    def hook(_module, _input, output):
        pre["v"] = output.detach().view(-1).cpu().numpy()

    handle = model.value_fc.register_forward_hook(hook)
    with torch.no_grad():
        logits, value_pred = model(states)
    handle.remove()

    v_hat = value_pred.view(-1).detach().cpu().numpy()
    sat_share = float(np.mean(np.abs(pre["v"]) > 2.0))
    stats = {
        "n": len(holdout),
        "brier": brier_score(v_hat, z),
        "ece": scalar_ece(v_hat, z),
        "saturation": sat_share,
    }
    stats.update(policy_metrics_on_holdout(logits, target_policies_stacked))
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--buffer", required=True)
    ap.add_argument("--init_checkpoint", required=True)
    ap.add_argument("--holdout_frac", type=float, default=0.10)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--steps_per_epoch", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--value_weight_decay", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--split_seed", type=int, default=777)
    ap.add_argument(
        "--quick",
        action="store_true",
        help="Just the Adam/production config vs. held-out, no no-training baseline or "
        "AdamW comparison. For routine pipeline use (make debug); the full comparison "
        "mode is for one-off investigations.",
    )
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] device={device}")

    buffer = ReplayBuffer.load(args.buffer)
    train_buffer, holdout = split_buffer(buffer, args.holdout_frac, args.split_seed)
    print(f"[INFO] buffer={len(buffer)}  train={len(train_buffer)}  holdout={len(holdout)}")

    init_ckpt = torch.load(args.init_checkpoint, map_location=device)
    init_state_dict = init_ckpt["model_state_dict"]

    base_stats = None
    if not args.quick:
        # Baseline: measure the starting checkpoint's own held-out calibration (before
        # any further training at all), for reference.
        base_model = PolicyValueNet(board_size=8).to(device)
        base_model.load_state_dict(init_state_dict)
        base_stats = evaluate_on_holdout(base_model, device, holdout)
        print(f"\n[Starting checkpoint, no further training] {base_stats}")

    configs = [("Adam (matches production training)", False)]
    if not args.quick:
        configs.append(("AdamW (decoupled weight decay)", True))

    results = []
    for name, use_adamw in configs:
        print(f"\n=== {name} ===")
        model = train_one_config(
            init_state_dict,
            device,
            train_buffer,
            args.epochs,
            args.steps_per_epoch,
            args.batch_size,
            args.lr,
            args.value_weight_decay,
            use_adamw,
            args.seed,
        )
        stats = evaluate_on_holdout(model, device, holdout)
        print(f"  held-out: {stats}")
        results.append((name, stats))

    print(f"\n=== SUMMARY (held-out set, n={len(holdout)}) ===")
    header = (
        f"{'config':45s}  {'brier':>8s}  {'ece':>8s}  {'sat%':>6s}  "
        f"{'pKL':>7s}  {'pEntropy':>8s}  {'top1':>6s}"
    )
    print(header)

    def _row(label: str, stats: dict) -> str:
        return (
            f"{label:45s}  {stats['brier']:8.4f}  {stats['ece']:8.4f}  "
            f"{stats['saturation'] * 100:5.1f}%  {stats['kl_median']:7.4f}  "
            f"{stats['entropy_median']:8.4f}  {stats['top1_agreement'] * 100:5.1f}%"
        )

    if base_stats is not None:
        print(_row("Starting checkpoint (no training)", base_stats))
    for name, stats in results:
        print(_row(name, stats))


if __name__ == "__main__":
    main()
