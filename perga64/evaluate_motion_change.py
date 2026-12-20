"""Compare the existing and change-sensitive forecasts on paired, fresh simulation seeds."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import csv
from dataclasses import replace
from itertools import product
import json
from math import hypot
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch

from . import evaluate_gate as gate, evaluate_intercept as intercept, evaluate_restart_phase as restart
from .adaptive_footprint_filter import CONFIRMED_WEIGHT, PROVISIONAL_WEIGHT, SIGMA_MULTIPLIER, MotionChangeForecast
from .evaluate_stress import Course, Event, make_scenario
from .footprint import BEACON_TICKS, FootprintWorld
from .footprint_filter import smooth_footprints
from .simulation import DT, EPISODE_TICKS
from .splits import SPLITS
from .summarize_stress_runs import band, load_episodes, summarize
from .train_footprint import write_csv

SEEDS = list(range(3300, 3332))
COURSES = ("stop_go_155", "stop_go_175", "stop_go_195", "turn_90_175", "straight")
CHANNELS = ["clean", "bursts", "miss_15s", "miss_15s_20s"]
NOISE = 0.25
OFFSET = 3.0


def manifest() -> list[dict]:
    return [{"course": course, "channel": channel, "noise_std_m": NOISE, "seed": seed}
            for seed, course, channel in product(SEEDS, COURSES, CHANNELS)]


def scenario(row: dict):
    course_name = row["course"]
    if course_name.startswith("stop_go"):
        return restart.scenario(row, OFFSET)
    shared = restart.scenario({**row, "course": "stop_go_175"}, OFFSET)
    events = (Event(175, turn_degrees=90),) if course_name == "turn_90_175" else ()
    moving = make_scenario(row["seed"], Course(course_name, events=events), "clean", NOISE)
    return replace(shared, segments=moving.segments)


def protocol() -> dict:
    if set(SEEDS).intersection(seed for split in SPLITS.values() for seed in split):
        raise ValueError("new scenario seeds overlap the frozen splits")
    checkpoints = restart.protocol(channels=CHANNELS, seeds=SEEDS, start_offset_m=OFFSET)
    return {
        "device": "cpu", "scenario_seeds": SEEDS, "courses": list(COURSES), "channels": CHANNELS,
        "noise_std_m": NOISE, "start_offset_m": OFFSET, "teacher_margin_m": gate.TEACHER_MARGIN_M,
        "keep_smoothed_network_inputs": True, "keep_stale_close_teacher": True,
        "model_seeds": checkpoints["model_seeds"], "checkpoint_sha256": checkpoints["checkpoint_sha256"],
        "innovation_sigma_multiplier": SIGMA_MULTIPLIER, "provisional_old_weight": PROVISIONAL_WEIGHT,
        "confirmed_old_weight": CONFIRMED_WEIGHT, "forecast_horizon_for_evaluation_s": 5.0,
    }


def tracker_hook():
    states = {}

    def pick(world, _prediction):
        state = states.get(world)
        if state is None:
            state = states[world] = MotionChangeForecast(NOISE)
        predict = state.update(tuple(world.cache))
        return intercept.lead_target(world, predict)

    return states, pick


def teachers(out: Path) -> None:
    for method in ("original", "adaptive"):
        records = []
        original_lead = intercept.lead_target

        def pick(world, prediction):
            state = states.get(world)
            if state is None:
                state = states[world] = MotionChangeForecast(NOISE)
            return original_lead(world, state.update(tuple(world.cache)))

        for row in manifest():
            states = {}
            context = patch.object(intercept, "lead_target", pick) if method == "adaptive" else nullcontext()
            with context:
                result = intercept.rollout(scenario(row), "constant_acceleration", filter_footprints=True)
            records.append({**row, **result, "policy": method,
                            "suspicions": sum(s.suspicions for s in states.values()),
                            "confirmations": sum(s.confirmations for s in states.values())})
        write_csv(out / f"teacher-{method}.csv", records)
        print("teacher", method, sum(row["reunited"] for row in records), len(records), flush=True)

    errors = []
    for row in manifest():
        instance = scenario(row)
        world = FootprintWorld(instance)
        state = MotionChangeForecast(NOISE)
        old_predict = None
        old_history = ()
        samples, old_error, new_error = 0, 0.0, 0.0
        for tick in range(0, EPISODE_TICKS - BEACON_TICKS, 10):
            # Advance simulated clock through all beacon transmissions and cache expiry.
            world.tick = tick
            with patch.object(FootprintWorld, "done", new=False):
                world.observe()
            history = tuple(world.cache)
            adaptive = state.update(history)
            if history != old_history:
                old_predict = intercept.forecast(smooth_footprints(history), "constant_acceleration") if history else None
                old_history = history
            if old_predict is not None:
                target = tick + BEACON_TICKS
                x, y = world.odometry_position(*instance.group_position(target))
                ox, oy = old_predict(target)
                nx, ny = adaptive(target)
                samples += 1
                old_error += hypot(ox - x, oy - y)
                new_error += hypot(nx - x, ny - y)
        errors.append({**row, "samples": samples, "old_error_sum_m": old_error,
                       "new_error_sum_m": new_error, "suspicions": state.suspicions,
                       "confirmations": state.confirmations})
    write_csv(out / "forecast-errors.csv", errors)


def neural(out: Path, seed: int) -> None:
    models = gate.load_models(restart.RUNS / f"seed-{seed}")
    rows = manifest()
    for method in ("original", "adaptive"):
        _, pick = tracker_hook()
        context = patch.object(gate, "lead_target", pick) if method == "adaptive" else nullcontext()
        with patch.object(gate, "world_from_row", lambda row: FootprintWorld(scenario(row))), context:
            result = gate.rollout(models, rows, 144, teacher_margin_m=0.01, filter_footprints=True,
                                  filter_network_inputs=True, stale_close_teacher=True)
        for row in result:
            row["policy"] = method
        write_csv(out / f"gate-{method}-{seed}.csv", result)
        print(seed, method, sum(row["reunited"] for row in result), len(result), flush=True)


def paired_report(out: Path, filenames: list[tuple[Path, Path]]) -> dict:
    keys = {tuple(row.values()) for row in manifest()}
    results = {"original": [], "adaptive": []}
    delta, times = [], []
    counts = Counter()
    by_course = defaultdict(Counter)
    by_channel = defaultdict(Counter)
    for base, candidate in filenames:
        a = load_episodes(base, ("original",))["original"]
        b = load_episodes(candidate, ("adaptive",))["adaptive"]
        if a.keys() != b.keys() or a.keys() != keys:
            raise ValueError("comparison has unmatched scenario rows")
        results["original"].extend(a.values())
        results["adaptive"].extend(b.values())
        seed_delta, seed_times = defaultdict(list), defaultdict(list)
        for key, (old, old_s) in a.items():
            new, new_s = b[key]
            for group in (counts, by_course[key[0]], by_channel[key[1]]):
                group["original_successes"] += old
                group["adaptive_successes"] += new
                group["adaptive_only"] += new and not old
                group["original_only"] += old and not new
                group["episodes"] += 1
            seed_delta[key[-1]].append(100 * (int(new) - int(old)))
            seed_times[key[-1]].append(new_s - old_s)
        delta.append([mean(seed_delta[seed]) for seed in SEEDS])
        times.append([mean(seed_times[seed]) for seed in SEEDS])
    return {
        **{method: summarize(rows) for method, rows in results.items()}, **counts,
        "adaptive_minus_original_pp": mean(map(mean, delta)), "descriptive_95_interval_pp": band(delta),
        "adaptive_minus_original_s": mean(map(mean, times)), "descriptive_95_interval_s": band(times),
        "by_course": dict(by_course), "by_channel": dict(by_channel),
    }


def summarize_run(out: Path, locked: dict) -> None:
    errors = defaultdict(Counter)
    with (out / "forecast-errors.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            for group in ("all", row["course"]):
                errors[group].update({name: float(row[name]) for name in (
                    "samples", "old_error_sum_m", "new_error_sum_m", "suspicions", "confirmations")})
    output = {
        **locked,
        "teacher": paired_report(out, [(out / "teacher-original.csv", out / "teacher-adaptive.csv")]),
        "gate": paired_report(out, [(out / f"gate-original-{seed}.csv", out / f"gate-adaptive-{seed}.csv")
                                   for seed in locked["model_seeds"]]),
        "forecast_5s": {group: {
            "samples": int(row["samples"]), "suspicions": int(row["suspicions"]),
            "confirmations": int(row["confirmations"]),
            "old_mean_error_m": row["old_error_sum_m"] / row["samples"],
            "new_mean_error_m": row["new_error_sum_m"] / row["samples"],
        } for group, row in errors.items()},
    }
    (out / "summary.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("freeze")
    modes.add_parser("teacher")
    model = modes.add_parser("gate")
    model.add_argument("--seed", required=True, type=int)
    modes.add_parser("summarize")
    args = parser.parse_args()
    locked_path = args.out / "protocol.json"
    locked = protocol()
    if args.mode == "freeze":
        args.out.mkdir(parents=True)
        locked_path.write_text(json.dumps(locked, indent=2) + "\n", encoding="utf-8")
        return
    if locked != json.loads(locked_path.read_text(encoding="utf-8")):
        raise ValueError("protocol or checkpoint changed")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.mode == "teacher":
        teachers(args.out)
    elif args.mode == "gate":
        if args.seed not in locked["model_seeds"]:
            parser.error("unknown frozen model seed")
        neural(args.out, args.seed)
    else:
        summarize_run(args.out, locked)


if __name__ == "__main__":
    main()
