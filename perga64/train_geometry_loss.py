"""Compare the original DAgger loss with a differentiable command-scoring penalty."""

import argparse
import json
from math import pi
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor

from .evaluate_gate import HEADING_WEIGHT_M, LOOKAHEAD_SECONDS, load_models
from .simulation import MAX_WHEEL_SPEED_MPS, WHEELBASE_M
from .splits import SPLITS
from .train_cpu import batches
from .train_dagger import BATCH_SIZE, EPOCHS_PER_ROUND, LEARNING_RATE, POLICIES, ROUNDS, collect, epoch_order, fit_epoch, report
from .train_footprint import TURN_WEIGHT, losses, score, write_csv
from .train_stress import dataset_plan, record, validate

GEOMETRY_WEIGHT_M2_INVERSE = 5.0
GEOMETRY_TOLERANCE_M = 0.01


def geometry_score(commands: Tensor, waypoints: Tensor) -> Tensor:
    """Differentiable counterpart of the gate's half-second command projection."""
    left, right = (commands.clamp(-1.0, 1.0) * MAX_WHEEL_SPEED_MPS).unbind(-1)
    half_turn = (right - left) * LOOKAHEAD_SECONDS / (2 * WHEELBASE_M)
    travel = (left + right) * (LOOKAHEAD_SECONDS / 2) * torch.sinc(half_turn / pi)
    dx = waypoints[..., 0] - travel * half_turn.cos()
    dy = waypoints[..., 1] - travel * half_turn.sin()
    distance = torch.linalg.vector_norm(torch.stack((dx, dy), dim=-1), dim=-1)
    dot = dx * (2 * half_turn).cos() + dy * (2 * half_turn).sin()
    alignment = torch.where(distance > 1e-6, dot / distance.clamp_min(1e-6), 1.0)
    return distance + HEADING_WEIGHT_M * (1 - alignment.clamp(-1.0, 1.0))


def geometry_penalty(commands: Tensor, targets: Tensor, waypoints: Tensor) -> Tensor:
    score_gap = geometry_score(commands, waypoints) - geometry_score(targets, waypoints)
    error = (score_gap - GEOMETRY_TOLERANCE_M).relu().square()
    return (error * waypoints[..., 2]).mean()


def new_epoch(model: torch.nn.Module, optimizer: torch.optim.Optimizer, episodes: list,
              order_seed: int) -> tuple[float, float, float]:
    model.train()
    totals = [0.0, 0.0, 0.0]
    steps = 0
    for features, targets, valid, waypoints in batches(episodes, BATCH_SIZE,
                                                     epoch_order(episodes, order_seed)):
        optimizer.zero_grad(set_to_none=True)
        prediction, _ = model(features)
        predicted, label = prediction[valid], targets[valid]
        wheel, turn = losses(predicted, label)
        geometry = geometry_penalty(predicted, label, waypoints[valid])
        (wheel + TURN_WEIGHT * turn + GEOMETRY_WEIGHT_M2_INVERSE * geometry).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        count = valid.sum().item()
        steps += count
        for index, value in enumerate((wheel, turn, geometry)):
            totals[index] += count * value.item()
    return tuple(total / steps for total in totals)


def verify_replay(models: dict, directory: Path) -> None:
    for policy, model in models.items():
        saved = torch.load(directory / f"{policy}.pt", map_location="cpu", weights_only=True)
        if not all(torch.equal(value, saved["model_state"][key]) for key, value in model.state_dict().items()):
            raise RuntimeError(f"The matched old-loss replay disagrees with {directory / policy}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", required=True, type=Path)
    parser.add_argument("--old-dagger", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--smooth-network-inputs", action="store_true")
    args = parser.parse_args()
    if args.out.exists() or args.threads < 1:
        parser.error("choose a new output directory and a positive thread count")

    source = args.initial / f"seed-{args.seed}"
    old_directory = args.old_dagger / f"seed-{args.seed}"
    old = json.loads((old_directory / "summary.json").read_text(encoding="utf-8"))
    if old["validation_seeds"] != list(SPLITS["val"]) or old["model_seed"] != args.seed:
        parser.error("use the archived DAgger configuration for this seed")
    if (old["rounds"], old["epochs_per_round"], old["learning_rate"], old["turn_weight"]) != (
        ROUNDS, EPOCHS_PER_ROUND, LEARNING_RATE, TURN_WEIGHT
    ):
        parser.error("the archived optimization schedule does not match the replay settings")

    started = perf_counter()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    replay_models = load_models(source)
    new_models = load_models(source)
    replay_optimizers = {key: torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
                         for key, model in replay_models.items()}
    new_optimizers = {key: torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
                      for key, model in new_models.items()}
    data_seed = old["data_seed"]
    train_cases = dataset_plan("train", 4, data_seed)
    episodes = [record(row, with_waypoints=True) for row in train_cases]
    new_episodes = episodes
    if args.smooth_network_inputs:
        new_episodes = [record(row, with_waypoints=True, filter_network_inputs=True) for row in train_cases]
        for raw, filtered in zip(episodes, new_episodes, strict=True):
            if not torch.equal(raw[1], filtered[1]) or not torch.equal(raw[2], filtered[2]):
                raise RuntimeError("Input smoothing changed the archived teacher labels or waypoints")
    monitor = [record(row, filter_network_inputs=args.smooth_network_inputs)
               for row in dataset_plan("val", 1, data_seed)]
    evaluation = dataset_plan("val", len(SPLITS["val"]), data_seed)
    metrics = []
    manifest = []
    for round_id in range(1, ROUNDS + 1):
        cases = dataset_plan("train", 1, data_seed + 1009 * round_id)
        for name in POLICIES:
            filtered_records = [] if args.smooth_network_inputs else None
            records, counts = collect(replay_models[name], cases, with_waypoints=True,
                                      filtered_records=filtered_records)
            archived = next(row for row in old["collection"]
                            if row["round"] == round_id and row["collector"] == name)
            if any(counts[key] != archived[key] for key in ("episodes", "reunited", "steps")):
                raise RuntimeError("Old-loss replay did not reproduce the archived collection")
            if abs(counts["wheel_mse_against_teacher"] - archived["wheel_mse_against_teacher"]) > 1e-12:
                raise RuntimeError("Old-loss replay action errors differ from the archive")
            episodes.extend(tuple(torch.tensor(column) for column in row) for row in records)
            if filtered_records is not None:
                start = len(episodes) - len(records)
                new_episodes.extend((torch.tensor(inputs), raw[1], raw[2])
                                    for (inputs, _, _), raw in zip(filtered_records, episodes[start:], strict=True))
            manifest.append({"round": round_id, "collector": name, **counts})
        print(f"Seed {args.seed}: round {round_id}, verified {len(episodes)} shared trajectories", flush=True)

        for name in POLICIES:
            for epoch in range(1, EPOCHS_PER_ROUND + 1):
                order_seed = data_seed + 10_000 * round_id + epoch
                fit_epoch(replay_models[name], replay_optimizers[name], episodes, order_seed)
                wheel, turn, geometry = new_epoch(new_models[name], new_optimizers[name], new_episodes, order_seed)
                val_wheel, val_turn = score(new_models[name], monitor, BATCH_SIZE)
                metrics.append({
                    "policy": name, "round": round_id, "epoch": epoch,
                    "train_wheel_mse": wheel, "train_turn_mse": turn, "train_geometry_m2": geometry,
                    "val_wheel_mse": val_wheel, "val_turn_mse": val_turn,
                })
                print(f"Seed {args.seed} {name} round {round_id} epoch {epoch}: "
                      f"geometry {geometry:.6f}, val turn {val_turn:.6f}", flush=True)

    verify_replay(replay_models, old_directory)
    print(f"Seed {args.seed}: matched old-loss checkpoint exactly", flush=True)
    args.out.mkdir(parents=True)
    write_csv(args.out / "loss.csv", metrics)
    write_csv(args.out / "collection.csv", manifest)
    results = {}
    for name in POLICIES:
        old_ck = torch.load(old_directory / f"{name}.pt", map_location="cpu", weights_only=True)
        torch.save({**old_ck, "geometry_weight_m2_inverse": GEOMETRY_WEIGHT_M2_INVERSE,
                    "geometry_tolerance_m": GEOMETRY_TOLERANCE_M,
                    "smooth_network_inputs": args.smooth_network_inputs,
                    "model_state": new_models[name].state_dict()}, args.out / f"{name}.pt")
        if not args.smooth_network_inputs:
            results[name] = validate(new_models[name], evaluation, name, 144)
            print(f"Seed {args.seed} {name}: {report(results[name])}", flush=True)
    if results:
        write_csv(args.out / "validation.csv", results["bridge"] + results["control"])
    summary = {
        "model_seed": args.seed, "device": "cpu", "data_seed": data_seed,
        "validation_seeds": list(SPLITS["val"]), "rounds": ROUNDS, "epochs_per_round": EPOCHS_PER_ROUND,
        "learning_rate": LEARNING_RATE, "turn_weight": TURN_WEIGHT, "final_demos": len(episodes),
        "old_replay_exact": True, "geometry_weight_m2_inverse": GEOMETRY_WEIGHT_M2_INVERSE,
        "geometry_tolerance_m": GEOMETRY_TOLERANCE_M,
        "geometry_lookahead_seconds": LOOKAHEAD_SECONDS, "geometry_heading_weight_m": HEADING_WEIGHT_M,
        "smooth_network_inputs": args.smooth_network_inputs,
        "validation": {name: report(rows) for name, rows in results.items()},
        "wall_seconds": round(perf_counter() - started, 2),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
