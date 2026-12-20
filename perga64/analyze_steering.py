"""Audit imitation errors and swap forward/steering commands on validation."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median

import torch

from .model import BilateralPolicy
from .simulation import DT, MAX_WHEEL_SPEED_MPS, WheelCommand
from .splits import SPLITS
from .train_cpu import batches
from .train_footprint import write_csv
from .train_stress import dataset_plan, encode_history, record, world_from_row

POLICIES = ("bridge", "control")
COURSES = ("circle", "turn_90_mid", "stop_go")
MIXED = ("bridge_forward_control_turn", "control_forward_bridge_turn")
HARD_TURN_MPS = 0.20


def components(commands):
    left, right = commands.unbind(dim=-1)
    return (left + right) / 2, (right - left) / 2


@torch.inference_mode()
def audit(model: BilateralPolicy, demos: list, *, stride: int = 1) -> dict:
    bins = defaultdict(list)
    for features, targets, valid, _ in batches(demos, 16, list(range(len(demos)))):
        commands, _ = model(features)
        ticks = torch.arange(targets.shape[1])[None, :]
        valid = valid & (ticks % stride == 0)
        actual_speed, actual_turn = components(targets * MAX_WHEEL_SPEED_MPS)
        speed, turn = components(commands * MAX_WHEEL_SPEED_MPS)
        moving = (actual_turn.abs() * 2) >= HARD_TURN_MPS
        early = ticks < round(5.0 / DT)
        metrics = torch.stack(((speed-actual_speed).square(), (turn-actual_turn).square(),
                               actual_turn.abs(), turn.abs(), (turn*actual_turn <= 0).float()), dim=-1)
        for name, mask in (("all", valid), ("strong_turn", valid & moving),
                           ("other", valid & ~moving), ("first_five_seconds", valid & early)):
            bins[name].append(metrics[mask])
    result = {}
    for name, sequence in bins.items():
        values = torch.cat(sequence)
        a, b, c, d, e = values.double().mean(dim=0).tolist()
        result[name] = {"steps": len(values), "forward_mse_m2_s2": a, "turn_mse_m2_s2": b,
                        "mean_teacher_abs_turn_mps": c, "mean_model_abs_turn_mps": d,
                        "opposite_or_zero_fraction": e if name == "strong_turn" else None}
    return result


@torch.inference_mode()
def swap_rollouts(models: dict, examples: list[dict]) -> list[dict]:
    rows = []
    for start in range(0, len(examples), 144):
        chunk = examples[start:start + 144]
        worlds = [world_from_row(row) for row in chunk]
        active = list(range(len(chunk)))
        states = {name: None for name in POLICIES}
        clipped = [0] * len(active)
        closest = [world.distance_m for world in worlds]
        while active:
            inputs = torch.tensor([[encode_history(worlds[i], worlds[i].observe().fresh)] for i in active])
            outputs = {}
            for name, model in models.items():
                commands, states[name] = model(inputs, states[name])
                speed, turn = components(commands[:, 0] * MAX_WHEEL_SPEED_MPS)
                outputs[name] = list(zip(speed.tolist(), turn.tolist(), strict=True))
            retained = []
            for slot, world_id in enumerate(active):
                world = worlds[world_id]
                bridge_speed, bridge_turn = outputs["bridge"][slot]
                control_speed, control_turn = outputs["control"][slot]
                if chunk[world_id]["policy"] == MIXED[0]:
                    speed, turn = bridge_speed, control_turn
                else:
                    speed, turn = control_speed, bridge_turn
                requested = WheelCommand(speed - turn, speed + turn)
                applied = world.step(requested)
                clipped[world_id] += int(requested != applied)
                closest[world_id] = min(closest[world_id], world.distance_m)
                if not world.done:
                    retained.append(slot)
            if len(retained) < len(active):
                for name in POLICIES:
                    states[name] = states[name].reshape(1, len(active), 2, -1)[:, retained].flatten(1, 2)
                active = [active[slot] for slot in retained]
        for key, world, minimum, clip_count in zip(chunk, worlds, closest, clipped, strict=True):
            rows.append({**key, "reunited": world.reunited, "seconds": round(world.tick * DT, 1),
                         "closest_m": minimum, "clipped_steps": clip_count, "steps": world.tick})
    return rows


def summarize(rows: list[dict]) -> dict:
    return {"episodes": len(rows), "reunited": sum(row["reunited"] for row in rows),
            "mean_capped_s": mean(row["seconds"] for row in rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output directory")
    root = json.loads((args.runs / "summary.json").read_text(encoding="utf-8"))
    if root["validation_seeds"] != list(SPLITS["val"]):
        parser.error("requires the locked validation split")

    torch.set_num_threads(2)
    demos = [record(row) for row in dataset_plan("val", 1, root["setup"]["data_seed"])]
    keys = [row for row in dataset_plan("val", len(SPLITS["val"]), root["setup"]["data_seed"])
            if row["course"] in COURSES and row["channel"] == "bursts"]
    selected = {(row["course"], row["channel"], row["noise_std_m"], row["seed"]) for row in keys}
    examples = [{**row, "policy": mixed} for mixed in MIXED for row in keys]
    all_rows = []
    audits = {name: defaultdict(list) for name in POLICIES}
    disagreements = {name: [] for name in POLICIES}
    by_seed = {}
    for run in root["per_initialization"]:
        seed = run["seed"]
        directory = args.runs / f"seed-{seed}"
        models = {}
        raw = {name: {} for name in POLICIES}
        with (directory / "validation.csv").open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                key = (row["course"], row["channel"], float(row["noise_std_m"]), int(row["seed"]))
                if key[-1] not in SPLITS["val"]:
                    raise ValueError("diagnostic received a non-validation row")
                raw[row["policy"]][key] = {"reunited": row["reunited"] == "True",
                                           "seconds": float(row["seconds"]),
                                           "closest_m": float(row["closest_m"])}
        original = []
        for name in POLICIES:
            ck = torch.load(directory / f"{name}.pt", weights_only=True, map_location="cpu")
            model = BilateralPolicy(bridge=ck["bridge"], feature_count=ck["feature_count"])
            model.load_state_dict(ck["model_state"])
            models[name] = model.eval()
            for cell, values in audit(model, demos).items():
                audits[name][cell].append(values)
            other = POLICIES[1 - POLICIES.index(name)]
            for key, outcome in raw[name].items():
                if not outcome["reunited"] and raw[other][key]["reunited"]:
                    disagreements[name].append(outcome["closest_m"])
                if key in selected:
                    course, channel, noise, scenario_seed = key
                    original.append({"course": course, "channel": channel, "noise_std_m": noise,
                                     "seed": scenario_seed, "policy": name, **outcome,
                                     "clipped_steps": "", "steps": round(outcome["seconds"] / DT)})
        rows = original + swap_rollouts(models, examples)
        all_rows.extend({"model_seed": seed, **row} for row in rows)
        by_seed[seed] = {name: summarize([r for r in rows if r["policy"] == name])
                         for name in (*POLICIES, *MIXED)}
        print(seed, by_seed[seed], flush=True)

    summary = {
        "validation_seeds": list(SPLITS["val"]),
        "imitation_audit": {
            name: {cell: {metric: (values[0][metric] if metric == "steps" else
                                  mean(v[metric] for v in values) if values[0][metric] is not None else None)
                          for metric in values[0]}
                   for cell, values in bins.items()}
            for name, bins in audits.items()
        },
        "strong_turn_threshold_wheel_difference_mps": HARD_TURN_MPS,
        "exclusive_failures_full_validation": {
            name: {"count": len(values), "median_closest_m": median(values),
                   "fraction_closest_within_1_m": mean(v <= 1.0 for v in values)}
            for name, values in disagreements.items()
        },
        "swap_subset": {"courses": COURSES, "channel": "bursts", "noise_levels": [0.0, 0.25],
                        "scenarios_per_seed": len(keys)},
        "overall_swap": {name: summarize([r for r in all_rows if r["policy"] == name])
                         for name in (*POLICIES, *MIXED)},
        "swap_by_course": {
            course: {name: summarize([r for r in all_rows if r["policy"] == name and r["course"] == course])
                     for name in (*POLICIES, *MIXED)} for course in COURSES
        },
        "swap_by_initialization": by_seed,
        "clipped_swap_steps_fraction": {
            name: sum(r["clipped_steps"] for r in all_rows if r["policy"] == name)
                  / sum(r["steps"] for r in all_rows if r["policy"] == name)
            for name in MIXED
        },
    }
    args.out.mkdir(parents=True)
    write_csv(args.out / "episodes.csv", all_rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("validation_seeds", "swap_by_initialization")},
                     indent=2))


if __name__ == "__main__":
    main()
