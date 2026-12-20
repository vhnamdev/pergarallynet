"""Matched CPU comparison of geometric-only pursuit and neural gating with shared smoothing."""

import argparse
from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from .evaluate_intercept import rollout
from .evaluate_stress import CHANNELS, COURSES, NOISE_LEVELS, make_scenario
from .footprint_filter import ACCELERATION_RIDGE, RECENCY_DECAY_BEACONS
from .splits import SPLITS
from .summarize_stress_runs import band, load_episodes, summarize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--raw-teacher", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output directory")

    started = perf_counter()
    validation = list(SPLITS["val"])
    gate_config = json.loads((args.gate / "summary.json").read_text(encoding="utf-8"))
    if gate_config["evaluation_seeds"] != validation or not gate_config["smooth_footprints"]:
        parser.error("expected gate runs with smoothed footprints on the locked validation split")

    raw_teacher = load_episodes(args.raw_teacher, ("constant_acceleration",))["constant_acceleration"]
    teacher = {}
    teacher_rows = []
    for course, channel, noise, seed in product(COURSES, CHANNELS, NOISE_LEVELS, validation):
        key = course.name, channel, noise, seed
        scenario = make_scenario(seed, course, channel, noise)
        result = rollout(scenario, "constant_acceleration", filter_footprints=True)
        teacher[key] = result["reunited"], result["seconds"]
        teacher_rows.append({"course": course.name, "channel": channel, "noise_std_m": noise, **result})
    if set(raw_teacher) != set(teacher):
        raise ValueError("raw and filtered teacher conditions must match exactly")

    paired = defaultdict(list)
    rates_by_seed = []
    sample_deltas = defaultdict(list)
    time_deltas = defaultdict(list)
    for model_seed in gate_config["model_seeds"]:
        folder = args.gate / f"seed-{model_seed}"
        method = json.loads((folder / "forecast.json").read_text(encoding="utf-8"))
        if not method["smooth_footprints"]:
            raise ValueError(f"checkpoint {model_seed} did not use filtered footprints")
        gated = load_episodes(folder / "validation.csv", ("gate",))["gate"]
        if gated.keys() != teacher.keys():
            raise ValueError(f"unmatched scenario rows for checkpoint {model_seed}")
        per_scenario = defaultdict(lambda: defaultdict(list))
        per_scenario_time = defaultdict(lambda: defaultdict(list))
        grouped = defaultdict(list)
        for key, opponent in gated.items():
            _, _, noise, episode_seed = key
            baseline = teacher[key]
            paired[noise].append((baseline, opponent))
            grouped[noise].append(opponent)
            per_scenario[noise][episode_seed].append(100 * (int(opponent[0]) - int(baseline[0])))
            per_scenario_time[noise][episode_seed].append(opponent[1] - baseline[1])
        for noise in NOISE_LEVELS:
            sample_deltas[noise].append([mean(per_scenario[noise][seed]) for seed in validation])
            time_deltas[noise].append([mean(per_scenario_time[noise][seed]) for seed in validation])
        rates_by_seed.append({"model_seed": model_seed,
                              "gate_by_noise": {noise: summarize(rows) for noise, rows in grouped.items()}})

    by_noise = {}
    for noise in NOISE_LEVELS:
        pairs = paired[noise]
        by_noise[noise] = {
            "raw_teacher": summarize([row for key, row in raw_teacher.items() if key[2] == noise]),
            "filtered_teacher": summarize([row for key, row in teacher.items() if key[2] == noise]),
            "filtered_gate": summarize([gated for _, gated in pairs]),
            "gate_minus_teacher_pp": mean(map(mean, sample_deltas[noise])),
            "descriptive_95_interval_pp": band(sample_deltas[noise]),
            "gate_minus_teacher_capped_s": mean(map(mean, time_deltas[noise])),
            "paired_gate_only": sum(gated[0] and not base[0] for base, gated in pairs),
            "paired_teacher_only": sum(base[0] and not gated[0] for base, gated in pairs),
        }
    summary = {
        "device": "cpu", "split": "val", "evaluation_seeds": validation,
        "gate_model_seeds": gate_config["model_seeds"],
        "filter": {"recency_decay_beacons": RECENCY_DECAY_BEACONS, "acceleration_ridge": ACCELERATION_RIDGE},
        "by_noise": by_noise, "gate_per_initialization": rates_by_seed,
        "wall_seconds": round(perf_counter() - started, 2),
    }
    args.out.mkdir(parents=True)
    with (args.out / "teacher-episodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(teacher_rows[0]))
        writer.writeheader()
        writer.writerows(teacher_rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["by_noise"], indent=2))


if __name__ == "__main__":
    main()
