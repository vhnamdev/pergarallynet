"""Pair raw/filtered validation rollouts and score both forecasts on common histories."""

import argparse
from collections import defaultdict
from itertools import product
import json
from math import hypot
from pathlib import Path
from statistics import mean

from .evaluate_intercept import forecast, received_marks
from .evaluate_stress import CHANNELS, COURSES, NOISE_LEVELS, make_scenario
from .footprint import BEACON_TICKS, CACHE_SIZE, MAX_AGE_TICKS, FootprintWorld
from .footprint_filter import ACCELERATION_RIDGE, RECENCY_DECAY_BEACONS, smooth_footprints
from .simulation import DT, EPISODE_TICKS
from .splits import SPLITS
from .summarize_stress_runs import band, load_episodes, summarize


def forecast_errors() -> dict:
    """Evaluate positions five seconds ahead, separately from policies' stopping times."""
    stats = defaultdict(lambda: [0, 0.0, 0.0])
    for course, channel, noise, seed in product(COURSES, CHANNELS, NOISE_LEVELS, SPLITS["val"]):
        scenario = make_scenario(seed, course, channel, noise)
        world = FootprintWorld(scenario)
        received = received_marks(scenario)
        for now in range(0, EPISODE_TICKS - BEACON_TICKS, 10):
            marks = [mark for mark in received if 0 <= now - mark.tick < MAX_AGE_TICKS][-CACHE_SIZE:]
            if len(marks) < 3:
                continue
            time = now + BEACON_TICKS
            gx, gy = world.odometry_position(*scenario.group_position(time))
            values = stats[noise]
            values[0] += 1
            for index, history in enumerate((marks[-3:], smooth_footprints(marks)), start=1):
                x, y = forecast(history, "constant_acceleration")(time)
                values[index] += hypot(x - gx, y - gy)
    return {
        "horizon_seconds": BEACON_TICKS * DT,
        "by_noise_std_m": {noise: {"snapshots": n, "raw_mae_m": raw / n, "filtered_mae_m": filtered / n}
                           for noise, (n, raw, filtered) in stats.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    args = parser.parse_args()

    before = json.loads((args.before / "summary.json").read_text(encoding="utf-8"))
    after = json.loads((args.after / "summary.json").read_text(encoding="utf-8"))
    if before.get("smooth_footprints", False) or not after["smooth_footprints"]:
        parser.error("expected one raw and one filtered rollout set")
    for field in ("model_seeds", "evaluation_seeds", "lookahead_seconds", "heading_weight_m",
                  "teacher_margin_m", "stepping_seconds"):
        if before[field] != after[field]:
            parser.error(f"unmatched rollout settings: {field}")
    if before["evaluation_seeds"] != list(SPLITS["val"]):
        parser.error("expected the locked validation split")

    paired = defaultdict(list)
    seed_deltas = defaultdict(list)
    per_seed = []
    for seed in after["model_seeds"]:
        old = load_episodes(args.before / f"seed-{seed}" / "validation.csv", ("gate",))["gate"]
        new = load_episodes(args.after / f"seed-{seed}" / "validation.csv", ("gate",))["gate"]
        if set(old) != set(new) or {key[-1] for key in old} != set(SPLITS["val"]):
            raise ValueError(f"mismatched validation scenarios for checkpoint {seed}")
        effects = defaultdict(lambda: defaultdict(list))
        per_noise = defaultdict(list)
        for key, before_row in old.items():
            noise, episode_seed = key[2:]
            after_row = new[key]
            effect = 100 * (int(after_row[0]) - int(before_row[0]))
            effects[noise][episode_seed].append(effect)
            paired[noise].append((before_row, after_row))
            per_noise[noise].append((before_row, after_row))
        for noise, scenarios in effects.items():
            seed_deltas[noise].append([mean(scenarios[episode]) for episode in SPLITS["val"]])
        per_seed.append({
            "model_seed": seed,
            "by_noise": {noise: {"old_reunited": sum(a[0] for a, _ in rows),
                                 "filtered_reunited": sum(b[0] for _, b in rows)}
                         for noise, rows in per_noise.items()},
        })

    by_noise = {}
    for noise, rows in paired.items():
        by_noise[noise] = {
            "raw": summarize([a for a, _ in rows]),
            "filtered": summarize([b for _, b in rows]),
            "paired_new_minus_old_pp": mean(map(mean, seed_deltas[noise])),
            "descriptive_95_interval_pp": band(seed_deltas[noise]),
            "raw_only": sum(a[0] and not b[0] for a, b in rows),
            "filtered_only": sum(b[0] and not a[0] for a, b in rows),
        }
    result = {
        "split": "val", "evaluation_seeds": after["evaluation_seeds"], "model_seeds": after["model_seeds"],
        "filter": {"recency_decay_beacons": RECENCY_DECAY_BEACONS,
                   "acceleration_ridge": ACCELERATION_RIDGE, "max_window_marks": CACHE_SIZE},
        "by_noise": by_noise, "per_seed": per_seed, "forecast_errors": forecast_errors(),
        "raw_fallback_share": before["command_shares"]["teacher"],
        "filtered_fallback_share": after["command_shares"]["teacher"],
    }
    rendered = json.dumps(result, indent=2)
    (args.after / "paired-comparison.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
