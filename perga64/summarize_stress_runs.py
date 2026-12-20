"""Aggregate matched training runs with a paired bootstrap over both seed axes."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .splits import SPLITS

POLICIES = ("bridge", "control")


def load_episodes(path: Path, policies: tuple[str, ...]) -> dict:
    episodes = {name: {} for name in policies}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["policy"] not in episodes:
                continue
            key = row["course"], row["channel"], float(row["noise_std_m"]), int(row["seed"])
            policy = episodes[row["policy"]]
            if key in policy:
                raise ValueError(f"duplicate episode in {path}: {key}")
            policy[key] = (row["reunited"] == "True", float(row["seconds"]))
    return episodes


def summarize(rows: list[tuple[bool, float]]) -> dict:
    return {"successes": sum(success for success, _ in rows), "episodes": len(rows),
            "rate": mean(success for success, _ in rows),
            "mean_capped_s": mean(seconds for _, seconds in rows)}


def band(values: list[list[float]]) -> list[float]:
    """Resample matched training seeds and matched scenario seeds independently."""
    matrix = np.asarray(values)
    train, scenario = matrix.shape
    rng = np.random.default_rng(371)
    train_counts = rng.multinomial(train, [1 / train] * train, size=10000)
    scenario_counts = rng.multinomial(scenario, [1 / scenario] * scenario, size=10000)
    draws = ((train_counts @ matrix) * scenario_counts).sum(axis=1) / (train * scenario)
    return np.quantile(draws, (0.025, 0.975)).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--teacher", required=True, type=Path)
    parser.add_argument("--seeds", required=True, nargs="+", type=int)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
        parser.error("provide two or more distinct model seeds")

    teacher = load_episodes(args.teacher, ("constant_acceleration",))["constant_acceleration"]
    keys = sorted(teacher)
    val_seeds = list(SPLITS["val"])
    if {key[3] for key in keys} != set(val_seeds) or len(keys) != 72 * len(val_seeds):
        raise ValueError("teacher must contain all validation seeds across the 72 cells")

    per_run = []
    by_course = defaultdict(lambda: {name: [] for name in (*POLICIES, "teacher")})
    seed_deltas, time_deltas = [], []
    nominal_turn = {name: [] for name in (*POLICIES, "teacher")}
    all_episodes = {name: [] for name in POLICIES}
    metrics = ("val_wheel_mse", "val_turn_mse")
    final_mse = {name: {metric: [] for metric in metrics} for name in POLICIES}
    for key in keys:
        by_course[key[0]]["teacher"].append(teacher[key])
        if key[:3] == ("turn_90_mid", "bursts", 0.0):
            nominal_turn["teacher"].append(teacher[key])

    shared_manifest = None
    shared_setup = None
    for seed in args.seeds:
        directory = args.runs / f"seed-{seed}"
        config = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        if config["model_seed"] != seed or config["validation_seeds"] != val_seeds:
            raise ValueError(f"invalid seed metadata in {directory}")
        setup = {name: config[name] for name in (
            "device", "threads", "teacher", "layers", "features_per_side", "parameters_per_model",
            "turn_weight", "epochs", "data_seed", "train_demos", "train_unique_seeds",
            "train_per_cell", "val_monitor_demos", "validation_scenarios_per_policy",
        )}
        manifest = (directory / "teacher_manifest.csv").read_bytes()
        if shared_manifest is None:
            shared_manifest, shared_setup = manifest, setup
        if manifest != shared_manifest or setup != shared_setup or setup["device"] != "cpu":
            raise ValueError("expected identical CPU setup and teacher manifest in every run")

        with (directory / "loss.csv").open(newline="", encoding="utf-8") as stream:
            last_epoch = {row["policy"]: row for row in csv.DictReader(stream)
                          if int(row["epoch"]) == setup["epochs"]}
        for name in POLICIES:
            for metric in metrics:
                final_mse[name][metric].append(float(last_epoch[name][metric]))

        results = load_episodes(directory / "validation.csv", POLICIES)
        if any(set(rows) != set(keys) for rows in results.values()):
            raise ValueError(f"unpaired evaluation rows in {directory}")
        per_run.append({"seed": seed, "seconds": config["seconds"],
                        **{name: summarize(list(rows.values())) for name, rows in results.items()}})
        effects = defaultdict(list)
        times = defaultdict(list)
        for key in keys:
            a, b = (results[policy][key] for policy in POLICIES)
            effects[key[3]].append(100 * (int(a[0]) - int(b[0])))
            times[key[3]].append(a[1] - b[1])
            for name, result in zip(POLICIES, (a, b), strict=True):
                all_episodes[name].append(result)
                by_course[key[0]][name].append(result)
                if key[:3] == ("turn_90_mid", "bursts", 0.0):
                    nominal_turn[name].append(result)
        seed_deltas.append([mean(effects[val_seed]) for val_seed in val_seeds])
        time_deltas.append([mean(times[val_seed]) for val_seed in val_seeds])

    overall = {}
    for name, rows in all_episodes.items():
        overall[name] = {
            **summarize(rows),
            "between_initialization_sd_pp": stdev(100 * run[name]["rate"] for run in per_run),
        }
    overall["teacher"] = summarize(list(teacher.values()))
    summary = {
        "setup": shared_setup,
        "validation_seeds": val_seeds,
        "per_initialization": per_run,
        "overall": overall,
        "mean_final_imitation_mse": {name: {key: mean(values) for key, values in errors.items()}
                                     for name, errors in final_mse.items()},
        "paired_bridge_minus_control_pp": mean(map(mean, seed_deltas)),
        "paired_descriptive_95_interval_pp": band(seed_deltas),
        "paired_bridge_minus_control_capped_s": mean(map(mean, time_deltas)),
        "paired_descriptive_95_interval_s": band(time_deltas),
        "by_course": {course: {name: summarize(rows) for name, rows in policies.items()}
                      for course, policies in by_course.items()},
        "nominal_90_turn": {name: summarize(rows) for name, rows in nominal_turn.items()},
    }
    path = args.runs / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path}")
    print(json.dumps({key: value for key, value in summary.items() if key != "by_course"}, indent=2))


if __name__ == "__main__":
    main()
