"""Train matched 64-layer policies to imitate fixed-acceleration interception."""

import argparse
from collections import defaultdict
from collections.abc import Sequence
import csv
from itertools import cycle, islice, product
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import torch
from torch import Tensor

from .evaluate_intercept import forecast, lead_target
from .evaluate_stress import CHANNELS, COURSES, NOISE_LEVELS, compare, make_scenario
from .footprint import MAX_AGE_TICKS, Footprint, FootprintWorld, reference
from .footprint_filter import smooth_footprints
from .model import BilateralPolicy, LAYER_COUNT
from .simulation import DT, MAX_WHEEL_SPEED_MPS, WHEELBASE_M, WheelCommand
from .splits import SPLITS
from .train_cpu import batches
from .train_footprint import TURN_WEIGHT, losses, score, write_csv

FEATURE_COUNT = 14
INACTIVE = ((0.0,) * FEATURE_COUNT,) * 2
TEACHER = "constant_acceleration"


def dataset_plan(split: str, per_cell: int, seed: int) -> list[dict]:
    order = list(SPLITS[split])
    Random(seed).shuffle(order)
    stream = cycle(order)
    return [
        {"course": course.name, "channel": channel, "noise_std_m": noise, "seed": episode_seed}
        for course, channel, noise in product(COURSES, CHANNELS, NOISE_LEVELS)
        for episode_seed in islice(stream, per_cell)
    ]


def world_from_row(row: dict) -> FootprintWorld:
    course = next(course for course in COURSES if course.name == row["course"])
    scenario = make_scenario(row["seed"], course, row["channel"], row["noise_std_m"])
    return FootprintWorld(scenario)


def encode_history(world: FootprintWorld, fresh: bool, *,
                   footprints: Sequence[Footprint] | None = None
                   ) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Reflect lateral position and yaw so shared weights respect left-right symmetry."""
    left = [float(fresh), world.yaw_rate_rad_s / (2 * MAX_WHEEL_SPEED_MPS / WHEELBASE_M)]
    right = [left[0], -left[1]]
    marks = list(world.cache) if footprints is None else footprints
    for mark in marks[-1:-4:-1]:
        target = world.relative_target(mark)
        x, y = target.forward_m / 10.0, target.left_m / 10.0
        age = target.age_ticks / MAX_AGE_TICKS
        left.extend((1.0, x, y, age))
        right.extend((1.0, x, -y, age))
    missing = [0.0] * (FEATURE_COUNT - len(left))
    return tuple(left + missing), tuple(right + missing)


def encode_waypoint(observation) -> tuple[float, float, float]:
    target = observation.target
    return (0.0, 0.0, 0.0) if target is None else (target.forward_m, target.left_m, 1.0)


def record(row: dict, *, with_waypoints: bool = False,
           filter_network_inputs: bool = False) -> tuple[Tensor, Tensor, Tensor]:
    world = world_from_row(row)
    inputs, actions, waypoints = [], [], []
    last_history = ()
    last_observed = ()
    filtered = ()
    prediction = None
    while not world.done:
        observation = world.observe()
        observed = tuple(world.cache)
        history = observed[-3:]
        if history != last_history:
            prediction = forecast(history, TEACHER) if history else None
            last_history = history
        if filter_network_inputs and observed != last_observed:
            filtered = smooth_footprints(observed)
            last_observed = observed
        inputs.append(encode_history(world, observation.fresh,
                                     footprints=filtered if filter_network_inputs else None))
        if prediction is not None:
            target = world.relative_target(lead_target(world, prediction))
            observation = type(observation)(target, observation.fresh, observation.yaw_rate_rad_s)
        if with_waypoints:
            waypoints.append(encode_waypoint(observation))
        applied = world.step(reference(observation))
        actions.append((applied.left_mps / MAX_WHEEL_SPEED_MPS, applied.right_mps / MAX_WHEEL_SPEED_MPS))
    # The shared batch/score helpers expect a mask slot; this experiment scores all valid ticks.
    extra = torch.tensor(waypoints) if with_waypoints else torch.zeros(len(actions), dtype=torch.bool)
    return torch.tensor(inputs), torch.tensor(actions), extra


def train(model: BilateralPolicy, train_data: list, val_data: list,
          options: argparse.Namespace, label: str) -> list[dict]:
    shuffle = Random(options.data_seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    logs = []
    for epoch in range(options.epochs + 1):
        total, turn_total, steps = 0.0, 0.0, 0
        if epoch:
            model.train()
            order = list(range(len(train_data)))
            shuffle.shuffle(order)
            for features, targets, valid, _ in batches(train_data, options.batch_size, order):
                optimizer.zero_grad(set_to_none=True)
                commands, _ = model(features)
                wheel, turn = losses(commands[valid], targets[valid])
                (wheel + TURN_WEIGHT * turn).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                count = valid.sum().item()
                total += wheel.item() * count
                turn_total += turn.item() * count
                steps += count
        val_wheel, val_turn = score(model, val_data, options.batch_size)
        logs.append({"policy": label, "epoch": epoch,
                     "train_wheel_mse_online": total / steps if steps else None,
                     "train_turn_mse_online": turn_total / steps if steps else None,
                     "val_wheel_mse": val_wheel, "val_turn_mse": val_turn})
        print(f"{label:7} epoch {epoch:02} val wheel {val_wheel:.6f}  turn {val_turn:.6f}", flush=True)

    torch.save({
        "bridge": model.bridge, "feature_count": FEATURE_COUNT, "epoch": options.epochs,
        "teacher": TEACHER, "turn_weight": TURN_WEIGHT, "model_state": model.state_dict(),
    }, options.out / f"{label}.pt")
    return logs


@torch.inference_mode()
def validate(model: BilateralPolicy, manifest: list[dict], policy: str, batch_size: int) -> list[dict]:
    model.eval()
    rows = []
    for start in range(0, len(manifest), batch_size):
        examples = manifest[start:start + batch_size]
        worlds = [world_from_row(row) for row in examples]
        closest = [world.distance_m for world in worlds]
        traveled = [0.0] * len(worlds)
        active = list(range(len(worlds)))
        state = None
        while active:
            inputs = torch.tensor([[encode_history(worlds[i], worlds[i].observe().fresh)] for i in active])
            commands, state = model(inputs, state)
            speeds = (commands[:, 0] * MAX_WHEEL_SPEED_MPS).tolist()
            remaining = []
            for slot, (i, wheel_speeds) in enumerate(zip(active, speeds, strict=True)):
                world = worlds[i]
                applied = world.step(WheelCommand(*wheel_speeds))
                traveled[i] += abs(applied.left_mps + applied.right_mps) * DT / 2
                closest[i] = min(closest[i], world.distance_m)
                if not world.done:
                    remaining.append(slot)
            if len(remaining) < len(active):
                state = state.reshape(1, len(active), 2, -1)[:, remaining].flatten(1, 2)
                active = [active[slot] for slot in remaining]

        for example, world, minimum, distance in zip(examples, worlds, closest, traveled, strict=True):
            rows.append({**example, "policy": policy, "reunited": world.reunited,
                         "seconds": round(world.tick * DT, 1), "closest_m": minimum,
                         "traveled_m": distance, "beacons": world.beacons_received})
    return rows


def paired_summary(bridge: list[dict], control: list[dict]) -> tuple[dict, dict]:
    pairs = list(zip(bridge, control, strict=True))
    groups = defaultdict(list)
    for a, b in pairs:
        assert all(a[key] == b[key] for key in ("course", "channel", "noise_std_m", "seed"))
        groups[a["course"]].append((a, b))

    def summarize(items: list[tuple[dict, dict]]) -> dict:
        # Reuse the paired counters, naming the first and second policy explicitly.
        result = compare(items)
        translations = {"baseline": "bridge", "learned": "control"}
        for original, replacement in translations.items():
            result = {key.replace(original, replacement): value for key, value in result.items()}
        return result

    return summarize(pairs), {group: summarize(items) for group, items in groups.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--train-per-cell", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--validation-batch", type=int, default=144)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=64, help="model initialization seed")
    parser.add_argument("--data-seed", type=int, help="fixed demonstration and batch-order seed")
    args = parser.parse_args()
    if args.data_seed is None:
        args.data_seed = args.seed
    if min(args.train_per_cell, args.epochs, args.batch_size, args.validation_batch, args.threads) < 1:
        parser.error("counts must be positive")
    if args.train_per_cell > len(SPLITS["train"]):
        parser.error("training seeds per cell exceed the train split")
    if args.out.exists():
        parser.error("choose a new output directory")
    args.out.mkdir(parents=True)

    started = perf_counter()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    models = {name: BilateralPolicy(bridge=(name == "bridge"), feature_count=FEATURE_COUNT)
              for name in ("bridge", "control")}
    models["control"].load_state_dict(models["bridge"].state_dict())
    train_manifest = dataset_plan("train", args.train_per_cell, args.data_seed)
    val_monitor_manifest = dataset_plan("val", 1, args.data_seed)
    val_manifest = dataset_plan("val", len(SPLITS["val"]), args.data_seed)
    write_csv(args.out / "teacher_manifest.csv", [
        {"split": split, **row}
        for split, manifest in (("train", train_manifest), ("val_monitor", val_monitor_manifest))
        for row in manifest
    ])
    train_data = [record(row) for row in train_manifest]
    val_data = [record(row) for row in val_monitor_manifest]
    print(f"CPU: {len(train_data)} train demos, {len(val_data)} val demos, "
          f"{len(val_manifest)} closed-loop scenarios", flush=True)
    history = []
    for name, model in models.items():
        history.extend(train(model, train_data, val_data, args, name))
    write_csv(args.out / "loss.csv", history)

    results = {}
    for name, model in models.items():
        results[name] = validate(model, val_manifest, name, args.validation_batch)
        wins = sum(row["reunited"] for row in results[name])
        print(f"{name} validation: {wins}/{len(results[name])}", flush=True)
    write_csv(args.out / "validation.csv", results["bridge"] + results["control"])
    summary, courses = paired_summary(results["bridge"], results["control"])
    focus = [[r for r in results[policy] if r["course"] == "turn_90_mid"
              and r["channel"] == "bursts" and r["noise_std_m"] == 0.0]
             for policy in ("bridge", "control")]
    nominal_90, _ = paired_summary(*focus)
    metadata = {
        "device": "cpu", "threads": args.threads, "teacher": TEACHER,
        "layers": LAYER_COUNT, "features_per_side": FEATURE_COUNT,
        "parameters_per_model": sum(p.numel() for p in models["bridge"].parameters()),
        "turn_weight": TURN_WEIGHT, "epochs": args.epochs, "model_seed": args.seed,
        "data_seed": args.data_seed,
        "train_demos": len(train_manifest), "train_unique_seeds": len({r["seed"] for r in train_manifest}),
        "train_per_cell": args.train_per_cell, "val_monitor_demos": len(val_monitor_manifest),
        "validation_seeds": list(SPLITS["val"]), "validation_scenarios_per_policy": len(val_manifest),
        "paired_validation": summary, "by_course": courses, "nominal_90_turn": nominal_90,
        "seconds": round(perf_counter() - started, 2),
    }
    (args.out / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("Paired validation", summary, flush=True)
    print(f"Completed on CPU in {metadata['seconds']} s.", flush=True)


if __name__ == "__main__":
    main()
