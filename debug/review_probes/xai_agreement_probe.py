"""Per-position IG-vs-SHAP agreement from a stored attribution report (2026-11-21 review).

Reads the JSON written by scripts/xai_attributions.py (default:
checkpoints/xai/attributions.json) and prints, per position category, each position's
cosine agreement for both checkpoints, the paired difference, and the raw value outputs.
Read-only.

Usage (from the project root):
    uv run python debug/review_probes/xai_agreement_probe.py [attributions.json]
"""

import json
import sys
from collections import defaultdict

import numpy as np


def category(label):
    return "ply0" if label.startswith("ply0") else label.split("_", 1)[1]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/xai/attributions.json"
    with open(path) as f:
        report = json.load(f)
    print("positions:", len(report))

    rows = defaultdict(list)
    for entry in report:
        c1, c2 = entry["c1"], entry["c2"]
        rows[category(entry["label"])].append(
            (
                c1["ig_vs_shap_cosine"]["value"],
                c2["ig_vs_shap_cosine"]["value"],
                c1["ig_vs_shap_cosine"]["policy"],
                c2["ig_vs_shap_cosine"]["policy"],
                c1["value"],
                c2["value"],
                len(entry["moves"]),
            )
        )

    for name, values in rows.items():
        a = np.array(values)
        diff = a[:, 0] - a[:, 1]
        sd = diff.std(ddof=1) if len(diff) > 1 else float("nan")
        print(f"\n[{name}] n={len(a)}")
        print("  value cosine   c1:", np.round(a[:, 0], 2), " c2:", np.round(a[:, 1], 2))
        print("  policy cosine  c1:", np.round(a[:, 2], 2), " c2:", np.round(a[:, 3], 2))
        print(
            f"  value-cosine diff (c1 - c2): mean={diff.mean():+.3f} sd={sd:.3f}"
            f"  c1 > c2 in {int((diff > 0).sum())}/{len(diff)}"
        )
        print("  value outputs  c1:", np.round(a[:, 4], 2), " c2:", np.round(a[:, 5], 2))
        print("  plies:", a[:, 6].astype(int))


if __name__ == "__main__":
    main()
