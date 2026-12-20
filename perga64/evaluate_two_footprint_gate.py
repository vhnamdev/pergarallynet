"""Compare the frozen two-footprint gate and its geometric controller on fresh stress seeds."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from itertools import product
import json
from math import hypot
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

import torch

from . import evaluate_gate as gate, evaluate_intercept as intercept, evaluate_restart_phase as restart
from . import coverage_scenarios as extra
from .evaluate_stress import CHANNELS, COURSES, NOISE_LEVELS, make_scenario
from .footprint import BEACON_TICKS, FootprintWorld
from .simulation import DT, Outage, REUNION_RADIUS_M
from .splits import SPLITS
from .summarize_stress_runs import band, load_episodes, summarize
from .train_footprint import write_csv

SEEDS = list(range(3400, 3432))
OFFSETS = (3, 6)
COURSE_BY_NAME = {course.name: course for course in COURSES}
ALL_COURSES = {course.name: course for course in extra.PATHS}


def manifest(locked: dict | None = None) -> list[dict]:
    courses = COURSE_BY_NAME if locked is None else locked["courses"]
    channels = CHANNELS if locked is None else locked["channels"]
    noise_levels = NOISE_LEVELS if locked is None else locked["noise_levels_m"]
    seeds = SEEDS if locked is None else locked["scenario_seeds"]
    return [{"course": course, "channel": channel, "noise_std_m": noise, "seed": seed}
            for course, channel, noise, seed in product(courses, channels, noise_levels, seeds)]


def scenario(row: dict, offset: float):
    course = ALL_COURSES[row["course"]]
    channel = row["channel"]
    if channel == "miss_three_after_event":
        result = make_scenario(row["seed"], course, "clean", row["noise_std_m"])
        first = (course.stress_tick // BEACON_TICKS + 1) * BEACON_TICKS
        result = replace(result, channel=replace(result.channel, outages=(Outage(first, first + 3 * BEACON_TICKS),)))
    else:
        result = make_scenario(row["seed"], course, channel, row["noise_std_m"])
    if course.name == "figure_eight":
        result = extra.FigureEightScenario(**vars(result))
    pose = result.initial_pose
    gx, gy = result.group_position(0)
    dx, dy = pose.x_m - gx, pose.y_m - gy
    scale = offset / hypot(dx, dy)
    return replace(result, initial_pose=replace(pose, x_m=pose.x_m + scale * dx, y_m=pose.y_m + scale * dy))


def velocity_lead(world: FootprintWorld, _prediction):
    recent = tuple(world.cache)[-2:]
    return intercept.lead_target(world, intercept.forecast(recent, "velocity_2"))


def settings(*, coverage: bool = False) -> dict:
    seeds, offsets = (extra.SEEDS, extra.OFFSETS) if coverage else (SEEDS, OFFSETS)
    courses, channels, noise_levels = ((extra.PATHS, extra.DELIVERY, extra.NOISES) if coverage
                                       else (COURSES, CHANNELS, NOISE_LEVELS))
    if set(seeds).intersection(seed for split in SPLITS.values() for seed in split):
        raise ValueError("scenario seeds overlap an existing split")
    checkpoints = restart.protocol(channels=list(channels), seeds=list(seeds), start_offset_m=0.0)
    return {
        "device": "cpu", "threads": 2, "torch_version": str(torch.__version__),
        "scenario_seeds": list(seeds), "start_offsets_m": list(offsets), "courses": [c.name for c in courses],
        "channels": list(channels), "noise_levels_m": list(noise_levels),
        **({"scenario_suite": "literature_informed_coverage"} if coverage else {}),
        "model_seeds": checkpoints["model_seeds"], "checkpoint_sha256": checkpoints["checkpoint_sha256"],
        "teacher_margin_m": 0.01, "stale_close_teacher": True,
        "stale_age_s": BEACON_TICKS * DT, "stale_predicted_range_m": REUNION_RADIUS_M,
        "gate_network_inputs": "original causal smoothed features",
        "shared_forecast": "constant velocity from the latest two raw received footprints",
        "primary": "paired reunion within 75 seconds at each start offset",
        "secondary": "paired difference in mean elapsed time with timeouts capped at 75 seconds",
    }


def baseline(out: Path, offset: int, locked: dict) -> None:
    rows = [{**row, **intercept.rollout(scenario(row, offset), "velocity_2")} for row in manifest(locked)]
    write_csv(out / f"geometry-{offset}m.csv", rows)
    print(offset, "geometry", sum(row["reunited"] for row in rows), len(rows), flush=True)


def neural(out: Path, offset: int, seed: int, locked: dict) -> None:
    models = gate.load_models(restart.RUNS / f"seed-{seed}")
    with (
        patch.object(gate, "world_from_row", lambda row: FootprintWorld(scenario(row, offset))),
        patch.object(gate, "lead_target", velocity_lead),
    ):
        rows = gate.rollout(models, manifest(locked), 144, teacher_margin_m=0.01, stale_close_teacher=True,
                            filter_footprints=True, filter_network_inputs=True)
    write_csv(out / f"gate-{offset}m-{seed}.csv", rows)
    print(offset, seed, "gate", sum(row["reunited"] for row in rows), len(rows), flush=True)


def experiment_summary(out: Path, locked: dict) -> dict:
    scenarios = manifest(locked)
    seeds = locked["scenario_seeds"]
    keys = {tuple(row.values()) for row in scenarios}
    setup = {}
    for offset in locked["start_offsets_m"]:
        reference = load_episodes(out / f"geometry-{offset}m.csv", ("velocity_2",))["velocity_2"]
        if reference.keys() != keys:
            raise ValueError(f"geometric outcomes do not match the manifest for {offset}m")
        metrics = defaultdict(list)
        seed_success, seed_time = defaultdict(list), defaultdict(list)
        command_steps = Counter()
        unique_disagreements = set()
        for seed in locked["model_seeds"]:
            source = out / f"gate-{offset}m-{seed}.csv"
            result = load_episodes(source, ("gate",))["gate"]
            if result.keys() != keys:
                raise ValueError(f"unmatched observations for seed {seed}, offset {offset}")
            counts, elapsed = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
            for key, (caught, seconds) in result.items():
                course, channel, noise, scenario_seed = key
                success, geometry_seconds = reference[key]
                if caught != success:
                    unique_disagreements.add(key)
                for group in ("overall", f"course/{course}", f"channel/{channel}", f"noise/{noise}",
                              f"link-noise/{channel}/{noise}", f"cell/{course}/{channel}/{noise}"):
                    metrics[group].append((success, caught, geometry_seconds, seconds))
                    counts[group][scenario_seed].append(100 * (int(caught) - int(success)))
                    elapsed[group][scenario_seed].append(seconds - geometry_seconds)
            for group in counts:
                seed_success[group].append([mean(counts[group][s]) for s in seeds])
                seed_time[group].append([mean(elapsed[group][s]) for s in seeds])
            with source.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    selected = {name: int(row[f"{name}_steps"]) for name in gate.SOURCES}
                    if sum(selected.values()) != int(row["steps"]):
                        raise ValueError("command count mismatch")
                    command_steps.update(selected)

        groups = {}
        for group, rows in metrics.items():
            groups[group] = {
                "gate": summarize([(gc, gs) for _,gc,_,gs in rows]),
                "paired_geometry": summarize([(bc, bs) for bc,_,bs,_ in rows]),
                "gate_only": sum(gc and not bc for bc,gc,_,_ in rows),
                "geometry_only": sum(bc and not gc for bc,gc,_,_ in rows),
                "gate_minus_geometry_pp": mean(map(mean, seed_success[group])),
                "gate_minus_geometry_s": mean(map(mean, seed_time[group])),
                **({"interval_95_s": band(seed_time[group]), "interval_95_pp": band(seed_success[group])}
                   if group == "overall" else {}),
            }
        ranges = [FootprintWorld(scenario(row, offset)).distance_m for row in scenarios]
        setup[offset] = {
            "initial_range_m": {"median": median(ranges), "min": min(ranges), "max": max(ranges)},
            "geometry": summarize(list(reference.values())), "groups": groups,
            "unique_disagreeing_scenarios": len(unique_disagreements),
            "gate_command_shares": {name: n / sum(command_steps.values()) for name,n in command_steps.items()},
        }
    return {**locked, "by_offset": setup}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--coverage", action="store_true", help="use the expanded set of stress scenarios")
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("freeze")
    geometry = modes.add_parser("geometry")
    geometry.add_argument("--offset", type=int, required=True)
    model = modes.add_parser("gate")
    model.add_argument("--offset", type=int, required=True)
    model.add_argument("--seed", type=int, required=True)
    modes.add_parser("summarize")
    args = parser.parse_args()
    current = settings(coverage=args.coverage)
    path = args.out / "protocol.json"
    if args.mode == "freeze":
        args.out.mkdir(parents=True)
        path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        return
    if current != json.loads(path.read_text(encoding="utf-8")):
        raise ValueError("protocol or checkpoint changed")
    if args.mode in ("geometry", "gate") and args.offset not in current["start_offsets_m"]:
        parser.error("start offset is outside the frozen suite")
    torch.set_num_threads(current["threads"])
    torch.use_deterministic_algorithms(True)
    if args.mode == "geometry":
        baseline(args.out, args.offset, current)
    elif args.mode == "gate":
        if args.seed not in current["model_seeds"]:
            parser.error("model seed is outside the frozen set")
        neural(args.out, args.offset, args.seed, current)
    else:
        summary = experiment_summary(args.out, current)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
