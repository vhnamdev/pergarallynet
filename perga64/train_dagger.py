"""CPU-only DAgger fine-tuning for matched, frozen-start Perga64 checkpoint pairs."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import torch
from torch import Tensor

from .evaluate_gate import TEACHER_MARGIN_M, load_models, rollout as validate_gate
from .evaluate_intercept import forecast, lead_target
from .footprint import reference
from .footprint_filter import smooth_footprints
from .simulation import MAX_WHEEL_SPEED_MPS, WheelCommand, advance_pose
from .splits import SPLITS
from .train_cpu import batches
from .train_footprint import TURN_WEIGHT, losses, score, write_csv
from .train_stress import (
    TEACHER, dataset_plan, encode_history, encode_waypoint, record, validate, world_from_row,
)

POLICIES = ("bridge", "control")
ROUNDS = 2
EPOCHS_PER_ROUND = 2
LEARNING_RATE = 0.0005
BATCH_SIZE = 16
TILE_SIZE = 144


@torch.inference_mode()
def collect(model: torch.nn.Module, manifest: list[dict], batch_size: int = TILE_SIZE, *,
            with_waypoints: bool = False, filtered_records: list | None = None) -> tuple[list, dict]:
    """Collect raw learner rollouts and optionally save a filtered view of the same states."""
    if any(row["seed"] not in SPLITS["train"] for row in manifest):
        raise ValueError("DAgger collection only accepts training seeds")

    model.eval()
    raw = []
    successes = 0
    disagreement = 0.0
    steps = 0
    for start in range(0, len(manifest), batch_size):
        worlds = [world_from_row(row) for row in manifest[start:start + batch_size]]
        inputs = [[] for _ in worlds]
        filtered_inputs = [[] for _ in worlds] if filtered_records is not None else None
        targets = [[] for _ in worlds]
        waypoints = [[] for _ in worlds]
        histories = [()] * len(worlds)
        observed_histories = [()] * len(worlds)
        filtered_histories = [()] * len(worlds)
        forecasts = [None] * len(worlds)
        active = list(range(len(worlds)))
        state = None
        while active:
            features = []
            for index in active:
                world = worlds[index]
                observation = world.observe()
                encoded = encode_history(world, observation.fresh)
                features.append([encoded])
                inputs[index].append(encoded)
                observed = tuple(world.cache)
                if filtered_inputs is not None:
                    if observed != observed_histories[index]:
                        filtered_histories[index] = smooth_footprints(observed)
                        observed_histories[index] = observed
                    filtered_inputs[index].append(encode_history(
                        world, observation.fresh, footprints=filtered_histories[index],
                    ))
                history = observed[-3:]
                if history != histories[index]:
                    forecasts[index] = forecast(history, TEACHER) if history else None
                    histories[index] = history
                prediction = forecasts[index]
                if prediction is not None:
                    observation = replace(observation, target=world.relative_target(lead_target(world, prediction)))
                if with_waypoints:
                    waypoints[index].append(encode_waypoint(observation))
                _, label, _ = advance_pose(world.pose, reference(observation))
                targets[index].append((label.left_mps / MAX_WHEEL_SPEED_MPS,
                                       label.right_mps / MAX_WHEEL_SPEED_MPS))

            output, state = model(torch.tensor(features, dtype=torch.float32), state)
            commands = output[:, 0].tolist()
            retained = []
            for slot, index in enumerate(active):
                left, right = commands[slot]
                expected_left, expected_right = targets[index][-1]
                disagreement += ((left - expected_left) ** 2 + (right - expected_right) ** 2) / 2
                steps += 1
                world = worlds[index]
                world.step(WheelCommand(left * MAX_WHEEL_SPEED_MPS, right * MAX_WHEEL_SPEED_MPS))
                if not world.done:
                    retained.append(slot)
            if len(retained) < len(active):
                state = state.reshape(1, len(active), 2, -1)[:, retained].flatten(1, 2)
                active = [active[slot] for slot in retained]
        successes += sum(world.reunited for world in worlds)
        if with_waypoints:
            raw.extend(zip(inputs, targets, waypoints, strict=True))
        else:
            raw.extend(zip(inputs, targets, strict=True))
        if filtered_records is not None:
            columns = (filtered_inputs, targets, waypoints) if with_waypoints else (filtered_inputs, targets)
            filtered_records.extend(zip(*columns, strict=True))

    # Materialize ordinary tensors outside inference mode so autograd can save their views.
    return raw, {"episodes": len(manifest), "reunited": successes, "steps": steps,
                 "wheel_mse_against_teacher": disagreement / steps}


def make_dataset(raw: list) -> list[tuple[Tensor, Tensor, Tensor]]:
    return [(torch.tensor(inputs), torch.tensor(actions), torch.zeros(len(actions), dtype=torch.bool))
            for inputs, actions in raw]


def epoch_order(episodes: list, seed: int) -> list[int]:
    """Group similarly long traces to limit GRU padding, with shuffled batch order."""
    rng = Random(seed)
    indices = list(range(len(episodes)))
    rng.shuffle(indices)
    indices.sort(key=lambda index: len(episodes[index][0]))
    full = len(indices) // BATCH_SIZE * BATCH_SIZE
    groups = [indices[start:start + BATCH_SIZE] for start in range(0, full, BATCH_SIZE)]
    rng.shuffle(groups)
    return [index for group in groups for index in group] + indices[full:]


def fit_epoch(model: torch.nn.Module, optimizer: torch.optim.Optimizer, episodes: list,
              seed: int) -> tuple[float, float]:
    model.train()
    total = turn_total = steps = 0
    for features, targets, valid, _ in batches(episodes, BATCH_SIZE, epoch_order(episodes, seed)):
        optimizer.zero_grad(set_to_none=True)
        prediction, _ = model(features)
        wheel, turn = losses(prediction[valid], targets[valid])
        (wheel + TURN_WEIGHT * turn).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        n = valid.sum().item()
        total += n * wheel.item()
        turn_total += n * turn.item()
        steps += n
    return total / steps, turn_total / steps


def report(rows: list[dict]) -> dict:
    return {"episodes": len(rows), "reunited": sum(row["reunited"] for row in rows),
            "mean_capped_s": mean(row["seconds"] for row in rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.out.exists():
        parser.error("choose a new output directory")

    started = perf_counter()
    original = json.loads((args.frozen_runs / "summary.json").read_text(encoding="utf-8"))
    if original["validation_seeds"] != list(SPLITS["val"]):
        parser.error("expected the locked validation split")
    if args.seed not in [run["seed"] for run in original["per_initialization"]]:
        parser.error("seed must identify one of the frozen checkpoint pairs")
    if original["setup"]["turn_weight"] != TURN_WEIGHT or original["setup"]["teacher"] != TEACHER:
        parser.error("teacher and steering loss must match the frozen run")

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    models = load_models(args.frozen_runs / f"seed-{args.seed}")
    optimizers = {name: torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
                  for name, model in models.items()}
    data_seed = original["setup"]["data_seed"]
    initial = dataset_plan("train", original["setup"]["train_per_cell"], data_seed)
    validation = dataset_plan("val", len(SPLITS["val"]), data_seed)
    monitor = [record(row) for row in dataset_plan("val", 1, data_seed)]
    episodes = [record(row) for row in initial]
    captured_manifest = []
    statistics = []
    metrics = []
    for name, model in models.items():
        wheel, turn = score(model, monitor, BATCH_SIZE)
        metrics.append({"policy": name, "round": 0, "epoch": 0, "train_wheel_mse": None,
                        "train_turn_mse": None, "val_wheel_mse": wheel, "val_turn_mse": turn})
    args.out.mkdir(parents=True)
    for round_id in range(1, ROUNDS + 1):
        cases = dataset_plan("train", 1, data_seed + 1009 * round_id)
        # Both collectors run before either model is updated. Both models train on the aggregate.
        for name, model in models.items():
            raw, counts = collect(model, cases)
            episodes.extend(make_dataset(raw))
            statistics.append({"round": round_id, "collector": name, **counts})
            captured_manifest.extend({"round": round_id, "collector": name, **row} for row in cases)
            print(f"Seed {args.seed} round {round_id} collector {name}: {counts}", flush=True)

        for name, model in models.items():
            for epoch in range(1, EPOCHS_PER_ROUND + 1):
                order_seed = data_seed + 10_000 * round_id + epoch
                train_wheel, train_turn = fit_epoch(model, optimizers[name], episodes, order_seed)
                val_wheel, val_turn = score(model, monitor, BATCH_SIZE)
                metrics.append({"policy": name, "round": round_id, "epoch": epoch,
                                "train_wheel_mse": train_wheel, "train_turn_mse": train_turn,
                                "val_wheel_mse": val_wheel, "val_turn_mse": val_turn})
                print(f"Seed {args.seed} round {round_id} {name} epoch {epoch}: "
                      f"val wheel {val_wheel:.5f}, turn {val_turn:.5f}", flush=True)

    for name, model in models.items():
        torch.save({
            "bridge": model.bridge, "feature_count": model.input_layer.in_features,
            "epoch": ROUNDS * EPOCHS_PER_ROUND, "teacher": TEACHER, "turn_weight": TURN_WEIGHT,
            "model_state": model.state_dict(),
        }, args.out / f"{name}.pt")
    write_csv(args.out / "collection.csv", captured_manifest)
    write_csv(args.out / "loss.csv", metrics)

    outcomes = {}
    for name, model in models.items():
        outcomes[name] = validate(model, validation, name, TILE_SIZE)
        print(name, report(outcomes[name]), flush=True)
    outcomes["gate"] = validate_gate(models, validation, TILE_SIZE)
    print("gate", report(outcomes["gate"]), flush=True)
    write_csv(args.out / "validation.csv", [
        {**{key: value for key, value in row.items() if key in (
            "course", "channel", "noise_std_m", "seed", "policy", "reunited", "seconds",
        )}, **{key: row.get(key, "") for key in ("steps", "bridge_steps", "control_steps", "teacher_steps")}}
        for rows in outcomes.values() for row in rows
    ])
    info = {
        "device": "cpu", "threads": args.threads, "model_seed": args.seed, "data_seed": data_seed,
        "teacher": TEACHER, "rounds": ROUNDS, "epochs_per_round": EPOCHS_PER_ROUND,
        "learning_rate": LEARNING_RATE, "turn_weight": TURN_WEIGHT,
        "teacher_margin_m": TEACHER_MARGIN_M,
        "initial_demos": len(initial), "final_demos": len(episodes),
        "validation_seeds": list(SPLITS["val"]), "collection": statistics,
        "validation": {name: report(rows) for name, rows in outcomes.items()},
        "wall_seconds": round(perf_counter() - started, 2),
    }
    (args.out / "summary.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
