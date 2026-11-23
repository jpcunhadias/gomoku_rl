"""
Figure for the report: agreement with the rules (AUROC) by training stage, per method.

Reads the summary written by `scripts/evaluate_attributions.py summarise` and draws one line
per method across random weights, cycle 1, cycle 4 and cycle 8 of seed 2, with the two
baselines as reference lines. Shapley values, the method the demo page uses, is highlighted;
the other four are drawn in grey as context.

Usage (from the project root):
  uv run python scripts/plot_attribution_stages.py \\
      [--summary checkpoints/attribution_eval/summary.json]
      [--out docs/img/attribution_by_stage.png]
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STAGES = [
    ("random", "random\nweights"),
    ("s2c1", "cycle 1"),
    ("s2c4", "cycle 4"),
    ("s2c8", "cycle 8"),
]
METHODS = {
    "gradient_x_input": "Gradient x input",
    "integrated_gradients": "Integrated Gradients",
    "expected_gradients": "Expected gradients",
    "occlusion": "Occlusion",
    "shapley": "Shapley values",
}
HIGHLIGHT = "shapley"
INK, MUTED, GRID = "#0b0b0b", "#6f6d68", "#e1e0d9"
VIOLET, CONTEXT = "#6250d6", "#b5b3ab"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--summary", default="checkpoints/attribution_eval/summary.json")
    ap.add_argument("--out", default="docs/img/attribution_by_stage.png")
    args = ap.parse_args()
    with open(args.summary) as f:
        auroc = json.load(f)["localisation"]["auroc"]

    x = list(range(len(STAGES)))
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for name in METHODS:
        if name == HIGHLIGHT:
            continue
        ys = [auroc[name][s]["mean"] for s, _ in STAGES]
        ax.plot(x, ys, color=CONTEXT, linewidth=1.5, solid_capstyle="round", zorder=2)
    ys = [auroc[HIGHLIGHT][s]["mean"] for s, _ in STAGES]
    lo = [auroc[HIGHLIGHT][s]["lo"] for s, _ in STAGES]
    hi = [auroc[HIGHLIGHT][s]["hi"] for s, _ in STAGES]
    ax.fill_between(x, lo, hi, color=VIOLET, alpha=0.12, linewidth=0, zorder=3)
    ax.plot(x, ys, color=VIOLET, linewidth=2.2, marker="o", markersize=5, zorder=4)
    ax.annotate(f"{METHODS[HIGHLIGHT]} {ys[-1]:.2f}", (x[-1], ys[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", color=INK, fontsize=9)  # fmt: skip
    others_at = (x[2], auroc["gradient_x_input"]["s2c4"]["mean"])
    ax.annotate(
        "the other four methods",
        others_at,
        xytext=(10, -22),
        textcoords="offset points",
        color=MUTED,
        fontsize=8.5,
    )
    nearest = auroc["nearest"]["s2c8"]["mean"]
    for level, text in ((nearest, f"nearest stones ({nearest:.2f})"),
                        (0.5, "chance (0.50)")):  # fmt: skip
        ax.axhline(level, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.text(
            len(STAGES) - 1, level - 0.012, text, color=MUTED, fontsize=8.5, va="top", ha="right"
        )
    ax.set_xticks(x, [label for _, label in STAGES], fontsize=9, color=INK)
    ax.set_xlim(-0.2, len(STAGES) - 0.4)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("Agreement with the rules (AUROC)", fontsize=9, color=INK)
    ax.tick_params(axis="y", labelsize=8.5, colors=MUTED, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.set_title(
        "Heatmaps agree with the rules only once the network has learned them",
        fontsize=10.5, color=INK, loc="left", pad=12,
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(args.out, facecolor=fig.get_facecolor())
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
