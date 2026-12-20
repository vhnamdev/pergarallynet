"""Evaluate the frozen bridge and control checkpoints in closed-loop validation."""

import argparse
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from statistics import mean

import torch

from .model import BilateralPolicy, encode
from .simulation import (
    DT,
    EPISODE_TICKS,
    MAX_WHEEL_SPEED_MPS,
    REUNION_RADIUS_M,
    Observation,
    Scenario,
    Simulator,
    WheelCommand,
)
from .splits import SPLITS


@dataclass(frozen=True)
class Outcome:
    seed: int
    reunited: bool
    elapsed_seconds: float
    initial_distance_m: float
    closest_distance_m: float
    final_distance_m: float


@torch.inference_mode()
def rollouts(policy: BilateralPolicy, scenarios: list[Scenario]) -> list[Outcome]:
    simulators = [Simulator(scenario) for scenario in scenarios]
    initial = [simulator.distance_m for simulator in simulators]
    closest = initial.copy()
    inactive = encode(Observation(None, 0.0))
    state = None
    while not all(simulator.done for simulator in simulators):
        # Retain batch slots so each episode keeps its own GRU state.
        features = torch.tensor([
            [inactive if simulator.done else encode(simulator.observe())]
            for simulator in simulators
        ])
        commands, state = policy(features, state)
        wheel_speeds = (commands[:, 0] * MAX_WHEEL_SPEED_MPS).tolist()
        for index, (simulator, speeds) in enumerate(zip(simulators, wheel_speeds, strict=True)):
            if not simulator.done:
                simulator.step(WheelCommand(*speeds))
                closest[index] = min(closest[index], simulator.distance_m)

    return [
        Outcome(scenario.seed, simulator.reunited, round(simulator.tick * DT, 1),
                initial_distance, closest_distance, simulator.distance_m)
        for scenario, simulator, initial_distance, closest_distance in
        zip(scenarios, simulators, initial, closest, strict=True)
    ]


def summarize(results: list[Outcome]) -> dict:
    successes = [result for result in results if result.reunited]
    return {
        "reunited": len(successes),
        "episodes": len(results),
        "reunion_rate": len(successes) / len(results),
        "mean_capped_seconds": mean(result.elapsed_seconds for result in results),
        "mean_success_seconds": mean(result.elapsed_seconds for result in successes) if successes else None,
        "mean_closest_distance_m": mean(result.closest_distance_m for result in results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="directory with bridge.pt and control.pt")
    parser.add_argument("--out", type=Path, required=True, help="new directory for validation results")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.out.exists():
        parser.error("choose a new output directory to preserve existing results")

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    seeds = list(SPLITS["val"])
    scenarios = [Scenario.from_seed(seed) for seed in seeds]
    results = {}
    checkpoints = {}
    for name, bridge in (("bridge", True), ("control", False)):
        checkpoint = torch.load(args.run / f"{name}.pt", map_location="cpu", weights_only=True)
        if checkpoint["bridge"] != bridge:
            raise ValueError(f"{name}.pt has the wrong bridge setting")
        policy = BilateralPolicy(bridge=bridge)
        policy.load_state_dict(checkpoint["model_state"])
        policy.eval()
        results[name] = rollouts(policy, scenarios)
        checkpoints[name] = checkpoint["epoch"]

    paired = list(zip(results["bridge"], results["control"], strict=True))
    summary = {
        "split": "val",
        "device": "cpu",
        "threads": args.threads,
        "timeout_seconds": EPISODE_TICKS * DT,
        "reunion_radius_m": REUNION_RADIUS_M,
        "seeds": seeds,
        "checkpoint_epochs": checkpoints,
        "bridge": summarize(results["bridge"]),
        "control": summarize(results["control"]),
        "paired": {
            "both": sum(a.reunited and b.reunited for a, b in paired),
            "bridge_only": sum(a.reunited and not b.reunited for a, b in paired),
            "control_only": sum(b.reunited and not a.reunited for a, b in paired),
            "neither": sum(not a.reunited and not b.reunited for a, b in paired),
        },
    }
    args.out.mkdir(parents=True)
    rows = [{"model": name, **asdict(outcome)} for name, scores in results.items() for outcome in scores]
    with (args.out / "episodes.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rendered = json.dumps(summary, indent=2)
    (args.out / "summary.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
