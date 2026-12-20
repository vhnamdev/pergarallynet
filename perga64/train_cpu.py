"""Paired CPU behavior cloning on Perga64 train and validation episodes."""

import argparse
import csv
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from .model import BilateralPolicy, LAYER_COUNT, encode
from .simulation import MAX_WHEEL_SPEED_MPS, ReferencePilot, Scenario, Simulator
from .splits import SPLITS


def record(seed: int) -> tuple[Tensor, Tensor, Tensor]:
    scenario = Scenario.from_seed(seed)
    sim = Simulator(scenario)
    pilot = ReferencePilot()
    observations, actions, outages = [], [], []
    while not sim.done:
        observation = sim.observe()
        observations.append(encode(observation))
        outages.append(any(outage.contains(sim.tick) for outage in scenario.outages))
        action = sim.step(pilot(observation))
        actions.append((action.left_mps / MAX_WHEEL_SPEED_MPS,
                        action.right_mps / MAX_WHEEL_SPEED_MPS))
    return torch.tensor(observations), torch.tensor(actions), torch.tensor(outages)


def batches(episodes: list[tuple[Tensor, Tensor, Tensor]], size: int, order: list[int]):
    for start in range(0, len(order), size):
        examples = [episodes[index] for index in order[start:start + size]]
        features, targets, outages = zip(*examples, strict=True)
        lengths = torch.tensor([len(example) for example in features])
        inputs = pad_sequence(features, batch_first=True)
        valid = torch.arange(inputs.shape[1])[None, :] < lengths[:, None]
        yield (inputs, pad_sequence(targets, batch_first=True), valid,
               pad_sequence(outages, batch_first=True))


def score(model: BilateralPolicy, episodes: list, size: int) -> tuple[float, float | None]:
    model.eval()
    total = outage_total = 0.0
    steps = outage_steps = 0
    with torch.inference_mode():
        for features, targets, valid, outages in batches(episodes, size, list(range(len(episodes)))):
            commands, _ = model(features)
            squared = (commands - targets).square().mean(dim=-1)
            total += squared[valid].sum().item()
            outage_total += squared[outages].sum().item()
            steps += valid.sum().item()
            outage_steps += outages.sum().item()
    return total / steps, outage_total / outage_steps if outage_steps else None


def train(
    model: BilateralPolicy, train_set: list, val_set: list, args: argparse.Namespace, name: str
) -> list[dict]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    shuffle = Random(args.seed)
    history = []
    best_val = float("inf")
    for epoch in range(args.epochs + 1):
        if epoch:
            model.train()
            order = list(range(len(train_set)))
            shuffle.shuffle(order)
            for features, targets, valid, _ in batches(train_set, args.batch_size, order):
                optimizer.zero_grad(set_to_none=True)
                commands, _ = model(features)
                loss = (commands[valid] - targets[valid]).square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        train_loss, _ = score(model, train_set, args.batch_size)
        val_loss, val_outage_loss = score(model, val_set, args.batch_size)
        history.append({
            "model": name,
            "epoch": epoch,
            "train_mse": train_loss,
            "val_mse": val_loss,
            "val_outage_mse": val_outage_loss,
        })
        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "bridge": model.bridge,
                "epoch": epoch,
                "model_state": model.state_dict(),
            }, args.out / f"{name}.pt")
        print(f"{name:8} epoch {epoch:02} train {train_loss:.6f}  val {val_loss:.6f}"
              f"  val outage {val_outage_loss:.6f}", flush=True)
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=64, help="model initialization and shuffle seed")
    parser.add_argument("--learning-rate", type=float, default=0.002)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch size, threads and learning rate must be positive")
    if args.out.exists():
        parser.error("choose a new output directory to preserve existing runs")
    args.out.mkdir(parents=True)

    started = perf_counter()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    control = BilateralPolicy(bridge=False)
    bridged = BilateralPolicy(bridge=True)
    bridged.load_state_dict(control.state_dict())
    counts = {name: sum(p.numel() for p in model.parameters())
              for name, model in (("bridge", bridged), ("control", control))}

    train_set = [record(seed) for seed in SPLITS["train"]]
    val_set = [record(seed) for seed in SPLITS["val"]]
    print(f"CPU, {args.threads} threads, {len(train_set)} train / {len(val_set)} val episodes,"
          f" {counts['bridge']:,} parameters per model", flush=True)
    rows = train(bridged, train_set, val_set, args, "bridge")
    rows += train(control, train_set, val_set, args, "control")
    with (args.out / "loss.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "device": "cpu",
        "torch_version": torch.__version__,
        "threads": args.threads,
        "layers": LAYER_COUNT,
        "parameters": counts,
        "episode_seeds": {name: list(SPLITS[name]) for name in ("train", "val")},
        "model_seed": args.seed,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "wall_seconds": round(perf_counter() - started, 2),
        "metric": "per-step normalized wheel-speed MSE on reference trajectories",
    }
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved both checkpoints and loss history to {args.out} ({metadata['wall_seconds']} s).")


if __name__ == "__main__":
    main()
