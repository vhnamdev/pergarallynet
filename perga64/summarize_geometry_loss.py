"""Pair new-loss validation rollouts with exact old-loss replay baselines."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from .splits import SPLITS
from .summarize_stress_runs import band, load_episodes, summarize

POLICIES = ("bridge", "control")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--old-dagger", required=True, type=Path)
    args = parser.parse_args()

    archived = json.loads((args.old_dagger / "summary.json").read_text(encoding="utf-8"))
    seeds = archived["model_seeds"]
    val = list(SPLITS["val"])
    totals = {name: {"old_loss": [], "geometry_loss": []} for name in POLICIES}
    deltas = {name: [] for name in POLICIES}
    capped_time_deltas = {name: [] for name in POLICIES}
    counts = {name: defaultdict(int) for name in POLICIES}
    per_seed, configurations = [], []

    for seed in seeds:
        folder = args.runs / f"seed-{seed}"
        meta = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        if meta["model_seed"] != seed or meta["validation_seeds"] != val or not meta["old_replay_exact"]:
            raise ValueError(f"seed {seed}: missing exact replay or matching validation")
        configurations.append({key: meta[key] for key in (
            "device", "rounds", "epochs_per_round", "learning_rate", "turn_weight", "final_demos",
            "geometry_weight_m2_inverse", "geometry_tolerance_m",
            "geometry_lookahead_seconds", "geometry_heading_weight_m",
        )})
        before = load_episodes(args.old_dagger / f"seed-{seed}" / "validation.csv", POLICIES)
        after = load_episodes(folder / "validation.csv", POLICIES)
        row = {"model_seed": seed, "wall_seconds": meta["wall_seconds"]}
        for name in POLICIES:
            keys = sorted(before[name])
            if set(keys) != set(after[name]) or len(keys) != 72 * len(val) or {key[-1] for key in keys} != set(val):
                raise ValueError(f"seed {seed}: unmatched validation cases")
            row[name] = {"old_loss": summarize(list(before[name].values())),
                         "geometry_loss": summarize(list(after[name].values()))}
            totals[name]["old_loss"].extend(before[name].values())
            totals[name]["geometry_loss"].extend(after[name].values())
            paired, times = defaultdict(list), defaultdict(list)
            for key in keys:
                previous, current = before[name][key], after[name][key]
                paired[key[-1]].append(100 * (int(current[0]) - int(previous[0])))
                times[key[-1]].append(current[1] - previous[1])
                if current[0] != previous[0]:
                    counts[name]["geometry_only" if current[0] else "old_only"] += 1
            deltas[name].append([mean(paired[episode_seed]) for episode_seed in val])
            capped_time_deltas[name].append([mean(times[episode_seed]) for episode_seed in val])
        per_seed.append(row)

    config = configurations[0]
    if not all(row == config for row in configurations):
        raise ValueError("configurations differ across trained seeds")
    overall = {
        name: {
            **{loss: summarize(rows) for loss, rows in totals[name].items()},
            "paired_new_minus_old_pp": mean(map(mean, deltas[name])),
            "descriptive_95_interval_pp": band(deltas[name]),
            "paired_new_minus_old_capped_s": mean(map(mean, capped_time_deltas[name])),
            "paired_counts": dict(counts[name]),
        } for name in POLICIES
    }
    summary = {"configuration": config, "split": "val", "model_seeds": seeds,
               "validation_seeds": val, "old_replay_exact": True, "overall": overall, "per_seed": per_seed}
    (args.runs / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
