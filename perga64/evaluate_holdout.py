"""Evaluate the frozen smoothed Perga64 gate and geometric baseline on the held-out split."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from .evaluate_gate import HEADING_WEIGHT_M, LOOKAHEAD_SECONDS, SOURCES, TEACHER_MARGIN_M, load_models
from .evaluate_gate import rollout as gate_rollout
from .evaluate_intercept import rollout as teacher_rollout
from .evaluate_stress import CHANNELS, COURSES, NOISE_LEVELS
from .footprint import BEACON_TICKS, CACHE_SIZE
from .footprint_filter import ACCELERATION_RIDGE, RECENCY_DECAY_BEACONS
from .simulation import DT, EPISODE_TICKS, REUNION_RADIUS_M
from .splits import SPLITS
from .summarize_stress_runs import band, load_episodes, summarize
from .train_footprint import write_csv
from .train_stress import TEACHER, dataset_plan, world_from_row

RUNS = Path("perga64/runs/geometry-loss-smoothed-inputs")
VALIDATION_COMPARISON = RUNS / "stale-close-validation" / "paired-comparison.json"
SOURCE_FILES = (
    "evaluate_holdout.py", "evaluate_gate.py", "evaluate_intercept.py", "evaluate_stress.py",
    "footprint.py", "footprint_filter.py", "model.py", "simulation.py", "splits.py", "train_stress.py",
    "summarize_stress_runs.py",
)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def protocol() -> dict:
    validation = json.loads(VALIDATION_COMPARISON.read_text(encoding="utf-8"))
    if (validation["evaluation_seeds"] != list(SPLITS["val"])
            or validation["teacher_margin_m"] != TEACHER_MARGIN_M
            or validation["gate_rule"]["minimum_beacon_age_s"] != BEACON_TICKS * DT
            or validation["gate_rule"]["maximum_predicted_range_m"] != REUNION_RADIUS_M):
        raise ValueError("holdout settings differ from the selected validation run")
    seed_settings = {}
    for seed in validation["model_seeds"]:
        folder = RUNS / f"seed-{seed}"
        metadata = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        if not metadata["smooth_network_inputs"] or metadata["model_seed"] != seed:
            raise ValueError(f"unexpected checkpoint for seed {seed}")
        seed_settings[str(seed)] = {
            "data_seed": metadata["data_seed"],
            "checkpoint_sha256": {name: digest(folder / f"{name}.pt") for name in SOURCES[:2]},
        }
    return {
        "device": "cpu", "threads": 2, "batch_size": 144, "torch_version": str(torch.__version__),
        "split": "test", "test_seeds": list(SPLITS["test"]), "model_seeds": validation["model_seeds"],
        "courses": [course.name for course in COURSES], "channels": CHANNELS, "noise_std_m": NOISE_LEVELS,
        "gate": {"teacher_margin_m": TEACHER_MARGIN_M, "filter_footprints": True,
                 "filter_network_inputs": True, "stale_close_teacher": True},
        "lookahead_s": LOOKAHEAD_SECONDS, "heading_weight_m": HEADING_WEIGHT_M,
        "beacon_age_min_s": BEACON_TICKS * DT, "predicted_range_max_m": REUNION_RADIUS_M,
        "reunion_radius_m": REUNION_RADIUS_M, "timeout_s": EPISODE_TICKS * DT,
        "footprint_filter": {"cache_size": CACHE_SIZE, "acceleration_ridge": ACCELERATION_RIDGE,
                             "recency_decay_beacons": RECENCY_DECAY_BEACONS},
        "primary_endpoint": "reunion within 75 seconds",
        "secondary_endpoint": "elapsed seconds with timeouts capped at 75",
        "strata": ["overall", "beacon noise standard deviation"],
        "validation_comparison_sha256": digest(VALIDATION_COMPARISON),
        "source_sha256": {name: digest(Path(__file__).with_name(name)) for name in SOURCE_FILES},
        "seed_settings": seed_settings,
    }


def as_json(data: dict) -> dict:
    return json.loads(json.dumps(data))


def evaluate_gate(out: Path, locked: dict, seed: int) -> None:
    settings = locked["seed_settings"][str(seed)]
    manifest = dataset_plan("test", len(locked["test_seeds"]), settings["data_seed"])
    models = load_models(RUNS / f"seed-{seed}")
    rows = gate_rollout(models, manifest, locked["batch_size"], **locked["gate"])
    write_csv(out, rows)


def evaluate_teacher(out: Path, locked: dict) -> None:
    first_seed = str(locked["model_seeds"][0])
    manifest = dataset_plan("test", len(locked["test_seeds"]), locked["seed_settings"][first_seed]["data_seed"])
    rows = [
        {**row, **teacher_rollout(world_from_row(row).scenario, TEACHER, filter_footprints=True)}
        for row in manifest
    ]
    write_csv(out, rows)


def summarize_comparison(out: Path, locked: dict) -> dict:
    expected = set(product(locked["courses"], locked["channels"], locked["noise_std_m"], locked["test_seeds"]))
    teacher = load_episodes(out / "teacher.csv", (TEACHER,))[TEACHER]
    if set(teacher) != expected:
        raise ValueError("incomplete or unmatched geometric baseline")
    noisy_groups = ("overall", *locked["noise_std_m"])
    neural = defaultdict(list)
    deltas = defaultdict(list)
    time_deltas = defaultdict(list)
    counts = defaultdict(Counter)
    command_steps = defaultdict(Counter)
    per_seed = {}

    for seed in locked["model_seeds"]:
        path = out / f"gate-{seed}.csv"
        gate = load_episodes(path, ("gate",))["gate"]
        if gate.keys() != teacher.keys():
            raise ValueError(f"unpaired test results for seed {seed}")
        per_seed[seed] = {}
        for group in noisy_groups:
            keys = sorted(key for key in expected if group == "overall" or key[2] == group)
            episodes = [gate[key] for key in keys]
            neural[group].extend(episodes)
            per_seed[seed][group] = summarize(episodes)
            effects = defaultdict(list)
            timing = defaultdict(list)
            for key in keys:
                caught, seconds = gate[key]
                baseline_caught, baseline_seconds = teacher[key]
                effects[key[-1]].append(100 * (int(caught) - int(baseline_caught)))
                timing[key[-1]].append(seconds - baseline_seconds)
                counts[group]["gate_only"] += caught and not baseline_caught
                counts[group]["teacher_only"] += baseline_caught and not caught
                counts[group]["both"] += caught and baseline_caught
                counts[group]["neither"] += not caught and not baseline_caught
            deltas[group].append([mean(effects[test_seed]) for test_seed in locked["test_seeds"]])
            time_deltas[group].append([mean(timing[test_seed]) for test_seed in locked["test_seeds"]])
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                steps = {source: int(row[f"{source}_steps"]) for source in SOURCES}
                forced = int(row["stale_close_teacher_steps"])
                if sum(steps.values()) != int(row["steps"]) or forced > steps["teacher"]:
                    raise ValueError(f"invalid command counts for seed {seed}")
                for group in ("overall", float(row["noise_std_m"])):
                    command_steps[group].update(steps)
                    command_steps[group]["stale_close_rule"] += forced

    by_stratum = {}
    for group in noisy_groups:
        steps = command_steps[group]
        all_steps = sum(steps[source] for source in SOURCES)
        by_stratum[group] = {
            "constant_acceleration": summarize([result for key, result in teacher.items()
                                                if group == "overall" or key[2] == group]),
            "gate": summarize(neural[group]),
            "gate_minus_teacher_pp": mean(map(mean, deltas[group])),
            "descriptive_95_interval_pp": band(deltas[group]),
            "gate_minus_teacher_capped_s": mean(map(mean, time_deltas[group])),
            "descriptive_95_interval_s": band(time_deltas[group]),
            "paired_outcomes": dict(counts[group]),
            "gate_command_shares": {source: count / all_steps for source, count in steps.items()},
        }
    return {"split": "test", "device": "cpu", "by_stratum": by_stratum, "by_initialization": per_seed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("freeze")
    modes.add_parser("teacher")
    gate = modes.add_parser("gate")
    gate.add_argument("--seed", required=True, type=int)
    modes.add_parser("summarize")
    args = parser.parse_args()
    manifest_path = args.out / "protocol.json"
    current = protocol()
    if args.mode == "freeze":
        args.out.mkdir(parents=True)
        write_json(manifest_path, current)
        return
    locked = json.loads(manifest_path.read_text(encoding="utf-8"))
    if locked != as_json(current):
        raise ValueError("frozen protocol, code, or checkpoint has changed")

    started = perf_counter()
    torch.set_num_threads(locked["threads"])
    torch.use_deterministic_algorithms(True)
    if args.mode == "gate":
        path = args.out / f"gate-{args.seed}.csv"
        if path.exists():
            raise FileExistsError(path)
        evaluate_gate(path, locked, args.seed)
    elif args.mode == "teacher":
        path = args.out / "teacher.csv"
        if path.exists():
            raise FileExistsError(path)
        evaluate_teacher(path, locked)
    else:
        summary = summarize_comparison(args.out, locked)
        write_json(args.out / "summary.json", summary)
        print(json.dumps(summary["by_stratum"], indent=2), flush=True)
    print(f"{args.mode} finished in {perf_counter() - started:.1f} s", flush=True)


if __name__ == "__main__":
    main()
