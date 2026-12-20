"""Compare beacon-age and intercept-distance rules on a new stop-and-go seed set."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from hashlib import sha256
from itertools import product
import json
from math import hypot, isfinite
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np
import torch

from . import evaluate_gate as gate
from .evaluate_intercept import rollout as teacher_rollout
from .evaluate_stress import Course, Event, make_scenario
from .footprint import BEACON_TICKS, GROUP_SPEED_MPS, FootprintWorld
from .simulation import DT, REUNION_RADIUS_M, Outage
from .splits import SPLITS
from .summarize_stress_runs import band, load_episodes, summarize
from .train_footprint import write_csv

RUNS = Path("perga64/runs/geometry-loss-smoothed-inputs")
SEEDS = tuple(range(3000, 3032))
RESTART_TICKS = (155, 165, 175, 185, 195)
CHANNELS = ("clean", "bursts", "miss_15s")
NOISE = 0.25
METHODS = ("original", "age_only", "distance_only", "both")


def schedule(channels: list[str], seeds: list[int]) -> list[dict]:
    if set(seeds).intersection(seed for split in SPLITS.values() for seed in split):
        raise ValueError("restart experiment requires seeds outside the existing splits")
    return [
        {"course": f"stop_go_{tick}", "channel": channel, "noise_std_m": NOISE, "seed": seed}
        for seed, tick, channel in product(seeds, RESTART_TICKS, channels)
    ]


def scenario(row: dict, start_offset_m: float = 0.0):
    tick = int(row["course"].rsplit("_", 1)[1])
    course = Course(row["course"], events=(Event(75, speed_mps=0.0),
                                          Event(tick, speed_mps=GROUP_SPEED_MPS)))
    channel = row["channel"]
    if channel in ("miss_15s", "miss_15s_20s"):
        result = make_scenario(row["seed"], course, "clean", NOISE)
        missed = (3,) if channel == "miss_15s" else (3, 4)
        outages = tuple(Outage(n * BEACON_TICKS - 5, n * BEACON_TICKS + 15) for n in missed)
        result = replace(result, channel=replace(result.channel, outages=outages))
    else:
        result = make_scenario(row["seed"], course, channel, NOISE)
    if start_offset_m:
        spawn = result.initial_pose
        gx, gy = result.group_position(0)
        dx, dy = spawn.x_m - gx, spawn.y_m - gy
        scale = start_offset_m / hypot(dx, dy)
        result = replace(result, initial_pose=replace(
            spawn, x_m=spawn.x_m + scale * dx, y_m=spawn.y_m + scale * dy,
        ))
    return result


def protocol(*, channels: list[str], seeds: list[int], start_offset_m: float) -> dict:
    summary = json.loads((RUNS / "summary.json").read_text())
    if gate.TEACHER_MARGIN_M != 0.01 or not summary["smooth_network_inputs"]:
        raise ValueError("expected the frozen smoothed checkpoints and original margin")
    model_seeds = summary["model_seeds"]
    schedule(channels, seeds)
    return {
        "experiment": "restart_phase", "device": "cpu", "model_seeds": model_seeds,
        "scenario_seeds": seeds, "restart_s": [round(tick * DT, 1) for tick in RESTART_TICKS],
        "stop_s": 7.5, "channels": channels,
        **({"start_offset_m": start_offset_m} if start_offset_m else {}),
        "beacon_std_m": NOISE,
        "teacher_margin_m": gate.TEACHER_MARGIN_M,
        "minimum_beacon_age_s": BEACON_TICKS * DT, "maximum_predicted_range_m": REUNION_RADIUS_M,
        "smooth_network_inputs": True, "smooth_forecast": True,
        "checkpoint_sha256": {
            str(seed): {name: sha256((RUNS / f"seed-{seed}" / f"{name}.pt").read_bytes()).hexdigest()
                        for name in gate.SOURCES[:2]} for seed in model_seeds
        },
    }


def evaluate_models(out: Path, seed: int, locked: dict) -> None:
    models = gate.load_models(RUNS / f"seed-{seed}")
    manifest = schedule(locked["channels"], locked["scenario_seeds"])
    selector = gate.select_commands

    for method in METHODS:
        worlds = []
        active_ticks = Counter()

        def make_world(row):
            world = FootprintWorld(scenario(row, locked.get("start_offset_m", 0.0)))
            worlds.append(world)
            return world

        def select(commands, targets, available, **kwargs):
            active = [(index, world) for index, world in enumerate(worlds) if not world.done]
            if len(active) != len(targets):
                raise RuntimeError("selector steps are out of sync with episode states")
            stale = np.array([world.tick - world.last_received_tick >= BEACON_TICKS
                              for _, world in active])
            near = np.linalg.norm(targets, axis=1) <= REUNION_RADIUS_M
            flags = {"original": np.zeros_like(stale), "age_only": stale,
                     "distance_only": near, "both": stale & near}
            force = flags[method] & available
            for slot in np.flatnonzero(force):
                active_ticks[active[slot][0]] += 1
            return selector(commands, targets, available & ~force, **kwargs)

        # Keep the archived production evaluator unchanged for exact test replay.
        with patch.object(gate, "world_from_row", make_world), patch.object(gate, "select_commands", select):
            rows = gate.rollout(models, manifest, len(manifest), teacher_margin_m=0.01,
                                filter_footprints=True, filter_network_inputs=True)
        for index, row in enumerate(rows):
            row["policy"] = method
            row["rule_active_steps"] = active_ticks[index]
            if row["rule_active_steps"] > row["teacher_steps"]:
                raise RuntimeError("rule fired without selecting the geometric command")
        write_csv(out / f"{method}-{seed}.csv", rows)
        print(seed, method, sum(row["reunited"] for row in rows), len(rows), flush=True)


def evaluate_teacher(out: Path, locked: dict) -> None:
    rows = [
        {**row, **teacher_rollout(scenario(row, locked.get("start_offset_m", 0.0)),
                                  "constant_acceleration", filter_footprints=True)}
        for row in schedule(locked["channels"], locked["scenario_seeds"])
    ]
    write_csv(out / "teacher.csv", rows)


def report(out: Path, locked: dict) -> dict:
    channels = locked["channels"]
    seeds = locked["scenario_seeds"]
    expected = {tuple(row.values()) for row in schedule(channels, seeds)}
    restart_by_course = {f"stop_go_{tick}": round(tick * DT, 1) for tick in RESTART_TICKS}
    teacher = load_episodes(out / "teacher.csv", ("constant_acceleration",))["constant_acceleration"]
    if teacher.keys() != expected:
        raise ValueError("incomplete geometric comparator")
    outcomes, effects, times = defaultdict(list), defaultdict(list), defaultdict(list)
    paired, steps = defaultdict(Counter), defaultdict(Counter)
    by_phase, by_channel, phase_channel = defaultdict(list), defaultdict(list), defaultdict(list)

    for seed in locked["model_seeds"]:
        original = load_episodes(out / f"original-{seed}.csv", ("original",))["original"]
        for method in METHODS:
            path = out / f"{method}-{seed}.csv"
            results = load_episodes(path, (method,))[method]
            if results.keys() != expected:
                raise ValueError(f"unmatched rows for {seed} {method}")
            seed_effects, seed_times = defaultdict(list), defaultdict(list)
            for key, (caught, elapsed) in results.items():
                old, old_time = original[key]
                reference, _ = teacher[key]
                outcomes[method].append((caught, elapsed))
                by_phase[method, key[0]].append((caught, elapsed))
                by_channel[method, key[1]].append((caught, elapsed))
                phase_channel[method, key[0], key[1]].append((caught, elapsed))
                paired[method]["rule_only_vs_original"] += caught and not old
                paired[method]["original_only"] += old and not caught
                paired[method]["rule_only_vs_teacher"] += caught and not reference
                paired[method]["teacher_only"] += reference and not caught
                paired[method]["caught_before_restart"] += caught and elapsed < restart_by_course[key[0]]
                seed_effects[key[-1]].append(100 * (int(caught) - int(old)))
                seed_times[key[-1]].append(elapsed - old_time)
            effects[method].append([mean(seed_effects[s]) for s in seeds])
            times[method].append([mean(seed_times[s]) for s in seeds])
            with path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    steps[method].update({field: int(row[field])
                                          for field in ("steps", "teacher_steps", "rule_active_steps")})

    by_method = {
        method: {
            **summarize(outcomes[method]), **paired[method],
            "delta_pp_vs_original": mean(map(mean, effects[method])),
            "descriptive_95_interval_pp": band(effects[method]),
            "delta_capped_s_vs_original": mean(map(mean, times[method])),
            "descriptive_95_interval_s": band(times[method]),
            "teacher_step_share": steps[method]["teacher_steps"] / steps[method]["steps"],
            "rule_active_step_share": steps[method]["rule_active_steps"] / steps[method]["steps"],
        } for method in METHODS
    }
    for key, outcome in teacher.items():
        by_phase["teacher", key[0]].append(outcome)
        by_channel["teacher", key[1]].append(outcome)
        phase_channel["teacher", key[0], key[1]].append(outcome)
    return {
        **locked, "by_method": by_method, "teacher": {
            **summarize(list(teacher.values())),
            "caught_before_restart": sum(caught and elapsed < restart_by_course[key[0]]
                                         for key, (caught, elapsed) in teacher.items()),
        },
        "by_restart_s": {
            str(round(tick * DT, 1)): {method: summarize(by_phase[method, f"stop_go_{tick}"])
                                       for method in (*METHODS, "teacher")} for tick in RESTART_TICKS
        },
        "by_channel": {channel: {method: summarize(by_channel[method, channel])
                                 for method in (*METHODS, "teacher")} for channel in channels},
        "by_restart_and_channel": {
            str(round(tick * DT, 1)): {
                channel: {method: summarize(phase_channel[method, f"stop_go_{tick}", channel])
                          for method in (*METHODS, "teacher")} for channel in channels
            } for tick in RESTART_TICKS
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    channels = parser.add_mutually_exclusive_group()
    channels.add_argument("--two-missed", action="store_true", help="evaluate only the two-missed-beacon stress arm")
    channels.add_argument("--all-channels", action="store_true", help="include the main and two-missed-beacon arms")
    parser.add_argument("--seed-start", type=int, default=SEEDS[0])
    parser.add_argument("--start-offset-m", type=float, default=0.0,
                        help="move the rover this many meters away from the group's initial position")
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("freeze")
    modes.add_parser("teacher")
    neural = modes.add_parser("gate")
    neural.add_argument("--seed", required=True, type=int)
    modes.add_parser("summarize")
    args = parser.parse_args()
    if not isfinite(args.start_offset_m) or args.start_offset_m < 0:
        parser.error("--start-offset-m must be finite and nonnegative")
    selected_channels = [] if args.two_missed else list(CHANNELS)
    if args.two_missed or args.all_channels:
        selected_channels.append("miss_15s_20s")
    current = protocol(channels=selected_channels, seeds=list(range(args.seed_start, args.seed_start + len(SEEDS))),
                       start_offset_m=args.start_offset_m)
    locked_path = args.out / "protocol.json"
    if args.mode == "freeze":
        args.out.mkdir(parents=True)
        locked_path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        return
    if current != json.loads(locked_path.read_text(encoding="utf-8")):
        raise ValueError("experiment protocol or checkpoint changed")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.mode == "teacher":
        evaluate_teacher(args.out, current)
    elif args.mode == "gate":
        if args.seed not in current["model_seeds"]:
            parser.error("unknown frozen initialization")
        evaluate_models(args.out, args.seed, current)
    else:
        result = report(args.out, current)
        (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result["by_method"], indent=2))


if __name__ == "__main__":
    main()
