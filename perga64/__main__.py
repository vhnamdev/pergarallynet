"""Inspect fixed splits or run a single simulation episode."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .simulation import DT, ReferencePilot, Scenario, Simulator
from .splits import SPLITS


def run_episode(split: str, index: int, trace_path: Path | None) -> dict:
    scenario = Scenario.from_seed(SPLITS[split][index])
    simulator = Simulator(scenario)
    pilot = ReferencePilot()
    frames = []
    replies = 0
    while not simulator.done:
        tick = simulator.tick
        observation = simulator.observe()
        replies += int(observation.has_reply)
        # Debug poses live outside the policy input and are never passed to it.
        before = simulator.pose
        command = simulator.step(pilot(observation))
        if trace_path is not None:
            frames.append({
                "tick": tick,
                "observation": {**asdict(observation), "has_reply": observation.has_reply},
                "applied_command": asdict(command),
                "debug_pose": asdict(before),
            })

    summary = {
        "split": split,
        "seed": scenario.seed,
        "reunited": simulator.reunited,
        "elapsed_seconds": round(simulator.tick * DT, 1),
        "remaining_distance_m": round(simulator.distance_m, 3),
        "replies_received": replies,
    }
    if trace_path is not None:
        trace = {
            "summary": summary,
            "seconds_per_tick": DT,
            "outages": [asdict(outage) for outage in scenario.outages],
            "frames": frames,
            "terminal_pose": asdict(simulator.pose),
        }
        trace_path.write_text(json.dumps(trace, separators=(",", ":")) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    split_parser = commands.add_parser("splits", help="show frozen seed ranges")
    split_parser.add_argument("--full", action="store_true", help="show every seed")
    run_parser = commands.add_parser("run", help="simulate with the local reference controller")
    run_parser.add_argument("--split", choices=SPLITS, default="train")
    run_parser.add_argument("--index", type=int, default=0)
    run_parser.add_argument("--trace", type=Path)
    args = parser.parse_args()

    if args.command == "splits":
        print(json.dumps({
            name: list(seeds) if args.full else {
                "count": len(seeds), "first_seed": seeds[0], "last_seed": seeds[-1]
            }
            for name, seeds in SPLITS.items()
        }, indent=2))
        return

    if not 0 <= args.index < len(SPLITS[args.split]):
        run_parser.error(f"index must be in 0..{len(SPLITS[args.split]) - 1}")
    print(json.dumps(run_episode(args.split, args.index, args.trace), indent=2))


if __name__ == "__main__":
    main()
