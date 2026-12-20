"""A geometric action selector for two frozen recurrent policies."""

import argparse
from collections import defaultdict
import csv
from dataclasses import replace
import json
from math import hypot
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .evaluate_intercept import forecast, lead_target
from .footprint import BEACON_TICKS, reference
from .footprint_filter import smooth_footprints
from .model import BilateralPolicy
from .simulation import DT, MAX_WHEEL_SPEED_MPS, REUNION_RADIUS_M, WHEELBASE_M, WheelCommand
from .splits import SPLITS
from .summarize_stress_runs import load_episodes, summarize
from .train_footprint import write_csv
from .train_stress import TEACHER, dataset_plan, encode_history, world_from_row

LOOKAHEAD_SECONDS = 0.5
HEADING_WEIGHT_M = 0.5
TEACHER_MARGIN_M = 0.01
LEGACY_TEACHER_MARGIN_M = 0.05
SOURCES = ("bridge", "control", "teacher")


def score_commands(commands: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Score candidate endpoints in each rover's current local frame."""
    wheels = np.clip(commands, -MAX_WHEEL_SPEED_MPS, MAX_WHEEL_SPEED_MPS)
    left, right = wheels[..., 0], wheels[..., 1]
    half_turn = (right - left) * LOOKAHEAD_SECONDS / (2 * WHEELBASE_M)
    travel = (left + right) * (LOOKAHEAD_SECONDS / 2) * np.sinc(half_turn / np.pi)
    dx = targets[:, None, 0] - travel * np.cos(half_turn)
    dy = targets[:, None, 1] - travel * np.sin(half_turn)
    distance = np.hypot(dx, dy)
    heading_dot = dx * np.cos(2 * half_turn) + dy * np.sin(2 * half_turn)
    alignment = np.divide(heading_dot, distance, out=np.ones_like(distance), where=distance > 1e-9)
    return distance + HEADING_WEIGHT_M * (1 - np.clip(alignment, -1.0, 1.0))


def select_commands(commands: np.ndarray, targets: np.ndarray,
                    allow_network: np.ndarray, *, teacher_margin_m: float = TEACHER_MARGIN_M
                    ) -> tuple[np.ndarray, np.ndarray]:
    scores = score_commands(commands, targets)
    best_network = scores[:, :2].argmin(axis=1)
    best_score = scores[np.arange(len(scores)), best_network]
    use_teacher = ~allow_network | (best_score > scores[:, 2] + teacher_margin_m)
    choice = np.where(use_teacher, 2, best_network)
    chosen = commands[np.arange(len(commands)), choice]
    return np.clip(chosen, -MAX_WHEEL_SPEED_MPS, MAX_WHEEL_SPEED_MPS), choice


def load_models(directory: Path) -> dict:
    models = {}
    for source in SOURCES[:2]:
        checkpoint = torch.load(directory / f"{source}.pt", map_location="cpu", weights_only=True)
        if checkpoint["bridge"] is not (source == "bridge"):
            raise ValueError(f"unexpected model in {directory / source}")
        model = BilateralPolicy(bridge=checkpoint["bridge"], feature_count=checkpoint["feature_count"])
        model.load_state_dict(checkpoint["model_state"])
        models[source] = model.eval()
    return models


@torch.inference_mode()
def rollout(models: dict, manifest: list[dict], batch_size: int, *,
            teacher_margin_m: float = TEACHER_MARGIN_M,
            near_target_teacher_m: float | None = None, filter_footprints: bool = False,
            filter_network_inputs: bool = False, stale_close_teacher: bool = False) -> list[dict]:
    if filter_network_inputs and not filter_footprints:
        raise ValueError("filtered network inputs require footprint smoothing")
    rows = []
    for start in range(0, len(manifest), batch_size):
        batch = manifest[start:start + batch_size]
        worlds = [world_from_row(row) for row in batch]
        closest = [world.distance_m for world in worlds]
        histories = [()] * len(worlds)
        filtered_histories = [()] * len(worlds)
        forecasts = [None] * len(worlds)
        source_steps = np.zeros((len(worlds), len(SOURCES)), dtype=np.int64)
        no_target_steps = [0] * len(worlds)
        stale_close_steps = [0] * len(worlds)
        active = list(range(len(worlds)))
        states = {name: None for name in models}
        while active:
            observations, targets, teacher_actions, available = [], [], [], []
            for index in active:
                world = worlds[index]
                observation = world.observe()
                observed = tuple(world.cache)
                history = observed if filter_footprints else observed[-3:]
                if history != histories[index]:
                    points = smooth_footprints(history) if filter_footprints else history
                    forecasts[index] = forecast(points, TEACHER) if points else None
                    filtered_histories[index] = points
                    histories[index] = history
                footprints = filtered_histories[index] if filter_network_inputs else None
                observations.append([encode_history(world, observation.fresh, footprints=footprints)])
                prediction = forecasts[index]
                target = None if prediction is None else world.relative_target(lead_target(world, prediction))
                prefer_teacher = (
                    stale_close_teacher and target is not None and target.age_ticks >= BEACON_TICKS
                    and hypot(target.forward_m, target.left_m) <= REUNION_RADIUS_M
                )
                available.append(target is not None and not prefer_teacher)
                if prefer_teacher:
                    stale_close_steps[index] += 1
                if target is None:
                    no_target_steps[index] += 1
                targets.append((target.forward_m, target.left_m) if target is not None else (0.0, 0.0))
                teacher_action = reference(replace(observation, target=target))
                teacher_actions.append((teacher_action.left_mps, teacher_action.right_mps))

            features = torch.tensor(observations, dtype=torch.float32)
            commands = []
            for name, model in models.items():
                output, states[name] = model(features, states[name])
                commands.append(output[:, 0].numpy() * MAX_WHEEL_SPEED_MPS)
            commands.append(np.asarray(teacher_actions))
            target_positions = np.asarray(targets)
            allow_network = np.asarray(available)
            if near_target_teacher_m is not None:
                allow_network &= np.linalg.norm(target_positions, axis=1) > near_target_teacher_m
            chosen, sources = select_commands(np.stack(commands, axis=1), target_positions,
                                              allow_network, teacher_margin_m=teacher_margin_m)
            retained = []
            for slot, index in enumerate(active):
                world = worlds[index]
                world.step(WheelCommand(*chosen[slot].tolist()))
                closest[index] = min(closest[index], world.distance_m)
                source_steps[index, sources[slot]] += 1
                if not world.done:
                    retained.append(slot)
            if len(retained) < len(active):
                for name in states:
                    states[name] = states[name].reshape(1, len(active), 2, -1)[:, retained].flatten(1, 2)
                active = [active[slot] for slot in retained]
        for index, (example, world) in enumerate(zip(batch, worlds, strict=True)):
            rows.append({
                **example, "policy": "gate", "reunited": world.reunited,
                "seconds": round(world.tick * DT, 1), "steps": world.tick, "closest_m": closest[index],
                **{f"{name}_steps": int(source_steps[index, slot]) for slot, name in enumerate(SOURCES)},
                "no_target_steps": no_target_steps[index],
                **({"stale_close_teacher_steps": stale_close_steps[index]} if stale_close_teacher else {}),
            })
    return rows


def checkpoint_seeds(configuration: dict) -> list[int]:
    if configuration["validation_seeds"] != list(SPLITS["val"]):
        raise ValueError("expected the locked validation split")
    if "model_seeds" in configuration:
        return configuration["model_seeds"]
    return [run["seed"] for run in configuration["per_initialization"]]


def evaluate(args: argparse.Namespace) -> None:
    out = args.out / f"seed-{args.seed}"
    if out.exists():
        raise ValueError(f"choose a new output directory: {out}")
    configuration = json.loads((args.runs / "summary.json").read_text(encoding="utf-8"))
    if args.seed not in checkpoint_seeds(configuration):
        raise ValueError("seed is not a member of the frozen checkpoint set")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    started = perf_counter()
    checkpoint_directory = args.runs / f"seed-{args.seed}"
    metadata = json.loads((checkpoint_directory / "summary.json").read_text(encoding="utf-8"))
    if metadata["model_seed"] != args.seed or metadata["validation_seeds"] != list(SPLITS["val"]):
        raise ValueError("checkpoint metadata does not match the requested seed and validation split")
    models = load_models(checkpoint_directory)
    manifest = dataset_plan("val", len(SPLITS["val"]), metadata["data_seed"])
    rows = rollout(models, manifest, args.batch_size, teacher_margin_m=args.teacher_margin,
                   filter_footprints=args.smooth_footprints,
                   filter_network_inputs=args.smooth_network_inputs,
                   stale_close_teacher=args.stale_close_teacher)
    out.mkdir(parents=True)
    write_csv(out / "validation.csv", rows)
    (out / "forecast.json").write_text(json.dumps({
        "teacher_margin_m": args.teacher_margin,
        "smooth_footprints": args.smooth_footprints,
        "smooth_network_inputs": args.smooth_network_inputs,
        "stale_close_teacher": args.stale_close_teacher,
    }) + "\n", encoding="utf-8")
    result = summarize([(row["reunited"], row["seconds"]) for row in rows])
    print(f"Seed {args.seed}: {result}, CPU {perf_counter()-started:.1f} s.", flush=True)


def aggregate(args: argparse.Namespace) -> None:
    configuration = json.loads((args.runs / "summary.json").read_text(encoding="utf-8"))
    model_seeds = checkpoint_seeds(configuration)
    teacher = load_episodes(args.teacher, ("constant_acceleration",))["constant_acceleration"]
    keys = set(teacher)
    if len(keys) != 72 * len(SPLITS["val"]) or {key[-1] for key in keys} != set(SPLITS["val"]):
        raise ValueError("teacher results must cover every locked validation scenario")
    episodes = {name: [] for name in ("gate", *SOURCES[:2])}
    paired = {name: defaultdict(int) for name in SOURCES}
    source_steps = defaultdict(int)
    per_seed = []
    courses = defaultdict(lambda: defaultdict(list))
    gate_settings = set()
    for seed in model_seeds:
        native = load_episodes(args.runs / f"seed-{seed}" / "validation.csv", SOURCES[:2])
        gate_path = args.out / f"seed-{seed}" / "validation.csv"
        gate = load_episodes(gate_path, ("gate",))["gate"]
        forecast_path = gate_path.with_name("forecast.json")
        forecast_settings = json.loads(forecast_path.read_text()) if forecast_path.exists() else {}
        gate_settings.add((forecast_settings.get("smooth_footprints", False),
                           forecast_settings.get("smooth_network_inputs", False),
                           forecast_settings.get("teacher_margin_m", LEGACY_TEACHER_MARGIN_M),
                           forecast_settings.get("stale_close_teacher", False)))
        if any(set(rows) != keys for rows in (*native.values(), gate)):
            raise ValueError(f"unpaired results in model seed {seed}")
        conditions = {"gate": gate, **native}
        per_seed.append({"model_seed": seed, **{name: summarize(list(rows.values()))
                                              for name, rows in conditions.items()}})
        for name, rows in conditions.items():
            episodes[name].extend(rows.values())
            for key, outcome in rows.items():
                courses[key[0]][name].append(outcome)
        for name, rows in {**native, "teacher": teacher}.items():
            for key in keys:
                gate_win, competitor_win = gate[key][0], rows[key][0]
                if gate_win != competitor_win:
                    paired[name]["gate_only" if gate_win else "competitor_only"] += 1
        with gate_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                counts = [int(row[f"{name}_steps"]) for name in SOURCES]
                if sum(counts) != int(row["steps"]):
                    raise ValueError("command counts do not sum to episode length")
                for name, count in zip(SOURCES, counts, strict=True):
                    source_steps[name] += count
                source_steps["no_target"] += int(row["no_target_steps"])

    if len(gate_settings) != 1:
        raise ValueError("cannot aggregate different gate settings")
    smooth_footprints_enabled, smooth_network_inputs, teacher_margin, stale_close_teacher = gate_settings.pop()
    for key, value in teacher.items():
        courses[key[0]]["teacher"].append(value)
    overall = {name: summarize(rows) for name, rows in episodes.items()}
    overall["teacher"] = summarize(list(teacher.values()))
    total_steps = sum(source_steps[name] for name in SOURCES)
    summary = {
        "device": "cpu", "split": "val", "evaluation_seeds": list(SPLITS["val"]),
        "model_seeds": model_seeds, "lookahead_seconds": LOOKAHEAD_SECONDS,
        "heading_weight_m": HEADING_WEIGHT_M, "teacher_margin_m": teacher_margin,
        "stepping_seconds": DT, "smooth_footprints": smooth_footprints_enabled,
        "smooth_network_inputs": smooth_network_inputs,
        "stale_close_teacher": stale_close_teacher,
        "overall": overall, "per_seed": per_seed,
        "gate_paired": {name: dict(counts) for name, counts in paired.items()},
        "command_steps": dict(source_steps),
        "command_shares": {name: source_steps[name] / total_steps for name in SOURCES},
        "by_course": {course: {name: summarize(rows) for name, rows in groups.items()}
                      for course, groups in courses.items()},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("overall", "gate_paired", "command_shares")}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    commands = parser.add_subparsers(dest="mode", required=True)
    run = commands.add_parser("run")
    run.add_argument("--seed", required=True, type=int)
    run.add_argument("--threads", default=2, type=int)
    run.add_argument("--batch-size", default=144, type=int)
    run.add_argument("--smooth-footprints", action="store_true")
    run.add_argument("--smooth-network-inputs", action="store_true")
    run.add_argument("--teacher-margin", type=float, default=TEACHER_MARGIN_M)
    run.add_argument("--stale-close-teacher", action="store_true",
                     help="use the teacher within the reunion radius after a missed beacon interval")
    summary = commands.add_parser("summarize")
    summary.add_argument("--teacher", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        if args.threads < 1 or args.batch_size < 1:
            parser.error("threads and batch size must be positive")
        if args.smooth_network_inputs and not args.smooth_footprints:
            parser.error("--smooth-network-inputs requires --smooth-footprints")
        if not np.isfinite(args.teacher_margin) or args.teacher_margin < 0:
            parser.error("--teacher-margin must be finite and nonnegative")
        evaluate(args)
    else:
        aggregate(args)


if __name__ == "__main__":
    main()
