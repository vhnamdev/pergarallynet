"""CPU pilot with moving groups, cached beacons and matched steering loss ablation."""

import argparse
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import torch
from torch import Tensor

from .footprint import (
    BEACON_TICKS,
    FOOTPRINT_FEATURES,
    GROUP_SPEED_MPS,
    FootprintObservation,
    FootprintScenario,
    FootprintWorld,
    encode,
    reference,
)
from .model import BilateralPolicy
from .simulation import DT, MAX_WHEEL_SPEED_MPS, WheelCommand
from .splits import SPLITS
from .train_cpu import batches

TURN_WEIGHT = 5.0


def record(scenario: FootprintScenario) -> tuple[Tensor, Tensor, Tensor]:
    world = FootprintWorld(scenario)
    inputs, actions, outages = [], [], []
    while not world.done:
        observation = world.observe()
        inputs.append(encode(observation))
        outages.append(any(outage.contains(world.tick) for outage in scenario.channel.outages))
        action = world.step(reference(observation))
        actions.append((action.left_mps / MAX_WHEEL_SPEED_MPS, action.right_mps / MAX_WHEEL_SPEED_MPS))
    return torch.tensor(inputs), torch.tensor(actions), torch.tensor(outages)


def losses(commands: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
    errors = commands - targets
    wheel_mse = errors.square().mean()
    turn_mse = ((errors[:, 1] - errors[:, 0]) / 2).square().mean()
    return wheel_mse, turn_mse


@torch.inference_mode()
def score(model: BilateralPolicy, episodes: list, batch_size: int) -> tuple[float, float]:
    model.eval()
    wheel_total = turn_total = count = 0
    for features, targets, valid, _ in batches(episodes, batch_size, list(range(len(episodes)))):
        commands, _ = model(features)
        wheel, turn = losses(commands[valid], targets[valid])
        steps = valid.sum().item()
        wheel_total += wheel.item() * steps
        turn_total += turn.item() * steps
        count += steps
    return wheel_total / count, turn_total / count


def train(model: BilateralPolicy, data: dict, options: argparse.Namespace, name: str,
          turn_weight: float) -> list[dict]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    shuffle = Random(options.seed)
    history = []
    for epoch in range(options.epochs + 1):
        if epoch:
            model.train()
            order = list(range(len(data["train"])))
            shuffle.shuffle(order)
            for inputs, targets, valid, _ in batches(data["train"], options.batch_size, order):
                optimizer.zero_grad(set_to_none=True)
                commands, _ = model(inputs)
                wheel, turn = losses(commands[valid], targets[valid])
                (wheel + turn_weight * turn).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        train_wheel, train_turn = score(model, data["train"], options.batch_size)
        val_wheel, val_turn = score(model, data["val"], options.batch_size)
        history.append({
            "model": name, "epoch": epoch,
            "train_wheel_mse": train_wheel, "train_turn_mse": train_turn,
            "val_wheel_mse": val_wheel, "val_turn_mse": val_turn,
        })
        print(f"{name:12} epoch {epoch:02} train {train_wheel:.5f} val wheel {val_wheel:.5f}"
              f" val turn {val_turn:.5f}", flush=True)

    torch.save({
        "bridge": model.bridge, "feature_count": FOOTPRINT_FEATURES, "epoch": options.epochs,
        "turn_weight": turn_weight, "model_state": model.state_dict(),
    }, options.out / f"{name}.pt")
    return history


@torch.inference_mode()
def rollout(scenarios: list[FootprintScenario], *, model: BilateralPolicy | None = None,
            route="latest") -> list[dict]:
    worlds = [FootprintWorld(scenario, route=route) for scenario in scenarios]
    traveled = [0.0] * len(worlds)
    closest = [world.distance_m for world in worlds]
    inactive = FootprintObservation(None, False, 0.0)
    state = None
    if model is not None:
        model.eval()
    while not all(world.done for world in worlds):
        observations = [inactive if world.done else world.observe() for world in worlds]
        if model is None:
            actions = [reference(observation) for observation in observations]
        else:
            inputs = torch.tensor([[encode(observation)] for observation in observations])
            commands, state = model(inputs, state)
            actions = [WheelCommand(*speed) for speed in (commands[:, 0] * MAX_WHEEL_SPEED_MPS).tolist()]
        for index, (world, action) in enumerate(zip(worlds, actions, strict=True)):
            if not world.done:
                applied = world.step(action)
                traveled[index] += abs(applied.left_mps + applied.right_mps) * DT / 2
                closest[index] = min(closest[index], world.distance_m)
    return [
        {
            "seed": world.scenario.channel.seed,
            "reunited": world.reunited, "seconds": round(world.tick * DT, 1),
            "distance_traveled_m": distance, "closest_m": nearest,
            "final_distance_m": world.distance_m, "beacons": world.beacons_received,
        }
        for world, distance, nearest in zip(worlds, traveled, closest, strict=True)
    ]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=64)
    args = parser.parse_args()
    if min(args.epochs, args.threads, args.batch_size) < 1:
        parser.error("epochs, threads and batch size must be positive")
    if args.out.exists():
        parser.error("choose a new output directory to preserve existing runs")
    args.out.mkdir(parents=True)
    started = perf_counter()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    plain = BilateralPolicy(bridge=True, feature_count=FOOTPRINT_FEATURES)
    turning = BilateralPolicy(bridge=True, feature_count=FOOTPRINT_FEATURES)
    turning.load_state_dict(plain.state_dict())
    scenarios = {split: [FootprintScenario.from_seed(seed) for seed in SPLITS[split]]
                 for split in ("train", "val")}
    data = {split: [record(scenario) for scenario in split_scenarios]
            for split, split_scenarios in scenarios.items()}
    history = train(plain, data, args, "wheel_mse", 0.0)
    history += train(turning, data, args, "steering_mse", TURN_WEIGHT)
    write_csv(args.out / "loss.csv", history)

    val = scenarios["val"]
    results = {
        "fifo_reference": rollout(val, route="fifo"),
        "latest_reference": rollout(val),
        "wheel_mse": rollout(val, model=plain),
        "steering_mse": rollout(val, model=turning),
    }
    metadata = {
        "device": "cpu",
        "threads": args.threads,
        "epochs": args.epochs,
        "model_seed": args.seed,
        "train_seeds": list(SPLITS["train"]),
        "val_seeds": list(SPLITS["val"]),
        "group_speed_mps": GROUP_SPEED_MPS,
        "beacon_interval_seconds": BEACON_TICKS * DT,
        "turn_weight": TURN_WEIGHT,
        "wall_seconds": round(perf_counter() - started, 2),
        "validation": {},
    }
    for name, outcomes in results.items():
        wins = [row for row in outcomes if row["reunited"]]
        summary = {
            "reunited": len(wins), "episodes": len(outcomes),
            "mean_capped_seconds": mean(row["seconds"] for row in outcomes),
            "mean_success_distance_m": mean(row["distance_traveled_m"] for row in wins) if wins else None,
            "mean_closest_m": mean(row["closest_m"] for row in outcomes),
        }
        metadata["validation"][name] = summary
        print(f"{name}: {summary}", flush=True)
    a, b = results["steering_mse"], results["wheel_mse"]
    pairs = list(zip(a, b, strict=True))
    metadata["paired_neural_success"] = {
        "both": sum(x["reunited"] and y["reunited"] for x, y in pairs),
        "steering_only": sum(x["reunited"] and not y["reunited"] for x, y in pairs),
        "wheel_only": sum(y["reunited"] and not x["reunited"] for x, y in pairs),
        "neither": sum(not x["reunited"] and not y["reunited"] for x, y in pairs),
    }
    write_csv(args.out / "validation.csv", [
        {"policy": name, **row} for name, outcomes in results.items() for row in outcomes
    ])
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
