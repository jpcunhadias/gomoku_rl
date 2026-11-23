"""
Collect what was measured about each checkpoint into one small file for the demo.

The demo shows, next to a model, how strong it is and how far its value estimate can be
trusted. Both come from the baseline run's result files; this script copies the relevant
numbers into demo/model_card.json so the page never hard-codes them.

  - rating: from the round-robin summary written by scripts/summarise_matches.py
    (one scale for every model, the random player at 0);
  - value head: from scripts/value_report.py run with the previous cycle's model, so each
    row scores a model on games it did not train on. The last cycle of a run has no later
    games, so it has no row.

Usage (from the project root):
  uv run python scripts/build_demo_model_card.py RESULTS_DIR [--out demo/model_card.json]

RESULTS_DIR holds roundrobin_summary.json and run/value_report_previous_model.json.
"""

import argparse
import json
import os
import re


def model_name(cycle_number: int) -> str:
    """c1_cycle207 is seed 2, cycle 7: the numbering scripts/run_baseline_seed.sh uses."""
    return f"s{cycle_number // 100}c{cycle_number % 100}"


def build(summary: dict, value_rows: list[dict], label: str) -> dict:
    value = {}
    for row in value_rows:
        value[model_name(row["model_cycle"])] = {
            "concordance": row["concordance"],
            "concordance_lo": row["concordance_lo"],
            "concordance_hi": row["concordance_hi"],
            "skill": row["skill"],
            "skill_lo": row["skill_lo"],
            "skill_hi": row["skill_hi"],
            "games": row["games"],
            "positions": row["positions"],
            "games_from_cycle": row["cycle"] % 100,
        }

    anchors, models = {}, {}
    for name, rating in summary["ratings"].items():
        entry = {"rating": rating["elo"], "rating_lo": rating["lo"], "rating_hi": rating["hi"]}
        match = re.fullmatch(r"s(\d+)c(\d+)", name)
        if match:
            entry.update(seed=int(match.group(1)), cycle=int(match.group(2)))
            entry["value"] = value.get(name)
            models[name] = entry
        else:
            anchors[name] = entry
    return {
        "source": {
            "run": label,
            "matches": len(summary["matches"]),
            "games": sum(m["games"] for m in summary["matches"]),
        },
        "anchors": anchors,
        "models": models,
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("results_dir")
    ap.add_argument("--out", default="demo/model_card.json")
    ap.add_argument("--label", default=None, help="Name of the run (default: the folder name)")
    args = ap.parse_args()

    with open(os.path.join(args.results_dir, "roundrobin_summary.json")) as f:
        summary = json.load(f)
    with open(os.path.join(args.results_dir, "run", "value_report_previous_model.json")) as f:
        value_rows = json.load(f)
    label = args.label or os.path.basename(os.path.normpath(args.results_dir))
    card = build(summary, value_rows, label)
    with open(args.out, "w") as f:
        json.dump(card, f, indent=1)
        f.write("\n")
    print(f"wrote {args.out}: {len(card['models'])} models, {len(card['anchors'])} anchors")


if __name__ == "__main__":
    main()
