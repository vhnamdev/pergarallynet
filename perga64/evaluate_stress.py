"""Compare frozen footprint predictors over a fixed validation stress matrix."""

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
import json
from math import cos, pi, sin
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

from .evaluate_intercept import CONSTANT_ACCELERATION_WEIGHTS, rollout
from .footprint import (
    BEACON_TICKS,
    GROUP_SPEED_MPS,
    S_CURVE_ARC_SECONDS,
    FootprintScenario,
    GroupPath,
)
from .simulation import DT, EPISODE_TICKS, Outage
from .splits import SPLITS
from .train_footprint import write_csv

POLICIES = ("constant_acceleration", "learned_linear_3")
CHANNELS = ("clean", "bursts", "miss_two_after_event")
NOISE_LEVELS = (0.0, 0.25)


@dataclass(frozen=True)
class Event:
    tick: int
    turn_degrees: float = 0.0
    speed_mps: float | None = None


@dataclass(frozen=True)
class Course:
    name: str
    family: GroupPath = "circle"
    events: tuple[Event, ...] = ()
    straight_segments: bool = True
    stress_tick: int = 75


COURSES = (
    Course("straight"),
    Course("circle", straight_segments=False),
    Course("s_curve", family="s_curve", straight_segments=False,
           stress_tick=round(S_CURVE_ARC_SECONDS / DT)),
    Course("turn_45", events=(Event(75, 45),)),
    Course("turn_90_early", events=(Event(55, 90),), stress_tick=55),
    Course("turn_90_mid", events=(Event(75, 90),)),
    Course("turn_90_late", events=(Event(95, 90),), stress_tick=95),
    Course("turn_135", events=(Event(75, 135),)),
    Course("u_turn", events=(Event(75, 180),)),
    Course("zigzag", events=(Event(75, 90), Event(175, -90), Event(275, 90))),
    Course("stop_go", events=(Event(75, speed_mps=0.0), Event(175, speed_mps=GROUP_SPEED_MPS))),
    Course("speed_burst", events=(Event(75, speed_mps=0.34), Event(225, speed_mps=0.12))),
)


@dataclass(frozen=True)
class Segment:
    tick: int
    x_m: float
    y_m: float
    heading_rad: float
    speed_mps: float

    def position(self, tick: int) -> tuple[float, float]:
        distance = (tick - self.tick) * DT * self.speed_mps
        return self.x_m + distance * cos(self.heading_rad), self.y_m + distance * sin(self.heading_rad)


@dataclass(frozen=True)
class StressScenario(FootprintScenario):
    segments: tuple[Segment, ...] = ()
    beacon_offsets: tuple[tuple[float, float], ...] = ()

    def group_position(self, tick: int) -> tuple[float, float]:
        if not self.segments:
            return super().group_position(tick)
        segment = next(part for part in reversed(self.segments) if part.tick <= tick)
        return segment.position(tick)

    def beacon_position(self, tick: int) -> tuple[float, float]:
        x, y = self.group_position(tick)
        dx, dy = self.beacon_offsets[tick // BEACON_TICKS]
        return x + dx, y + dy


def make_scenario(seed: int, course: Course, channel_name: str, noise_m: float) -> StressScenario:
    base = FootprintScenario.from_seed(seed, path=course.family)
    outages = base.channel.outages
    if channel_name == "clean":
        outages = ()
    elif channel_name == "miss_two_after_event":
        first_beacon = (course.stress_tick // BEACON_TICKS + 1) * BEACON_TICKS
        outages = (Outage(first_beacon, first_beacon + 2 * BEACON_TICKS),)

    segments = []
    if course.straight_segments:
        direction = 1 if base.angular_rate_rad_s > 0 else -1
        heading = base.starting_angle_rad + direction * pi / 2
        segments.append(Segment(0, *base.group_position(0), heading, GROUP_SPEED_MPS))
        for event in course.events:
            prior = segments[-1]
            heading = prior.heading_rad + direction * event.turn_degrees * pi / 180
            speed = prior.speed_mps if event.speed_mps is None else event.speed_mps
            segments.append(Segment(event.tick, *prior.position(event.tick), heading, speed))

    rng = Random(seed + 36_577)
    offsets = tuple((rng.gauss(0.0, noise_m), rng.gauss(0.0, noise_m))
                    for _ in range(EPISODE_TICKS // BEACON_TICKS + 1))
    return StressScenario(
        replace(base.channel, outages=outages), base.radius_m, base.starting_angle_rad,
        base.angular_rate_rad_s, base.initial_pose, base.path, tuple(segments), offsets,
    )


def compare(rows: list[tuple[dict, dict]]) -> dict:
    base_only = sum(base["reunited"] and not learned["reunited"] for base, learned in rows)
    learned_only = sum(learned["reunited"] and not base["reunited"] for base, learned in rows)
    both = sum(base["reunited"] and learned["reunited"] for base, learned in rows)
    base_seconds = mean(base["seconds"] for base, _ in rows)
    learned_seconds = mean(learned["seconds"] for _, learned in rows)
    return {
        "pairs": len(rows),
        "baseline_successes": both + base_only,
        "learned_successes": both + learned_only,
        "baseline_capped_seconds": base_seconds,
        "learned_capped_seconds": learned_seconds,
        "baseline_only": base_only,
        "learned_only": learned_only,
        "both": both,
        "neither": len(rows) - both - base_only - learned_only,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output directory")
    fit = json.loads(args.frozen_fit.read_text(encoding="utf-8"))
    if fit["fit_seeds"] != list(SPLITS["train"]):
        parser.error("frozen regression must have been fit on the established train split")
    weights = tuple(fit["coefficients"][key] for key in ("velocity", "midpoint_correction", "curvature"))

    started = perf_counter()
    episodes, cells = [], []
    all_pairs = []
    turn90_pairs = []
    by_course = defaultdict(list)
    by_channel = defaultdict(list)
    by_noise = defaultdict(list)
    seeds = list(SPLITS["val"])
    for course in COURSES:
        for channel_name in CHANNELS:
            for noise_m in NOISE_LEVELS:
                labels = {"course": course.name, "channel": channel_name, "noise_std_m": noise_m}
                pairs = []
                for seed in seeds:
                    scenario = make_scenario(seed, course, channel_name, noise_m)
                    base, learned = (rollout(scenario, mode, weights) for mode in POLICIES)
                    pairs.append((base, learned))
                    episodes.extend({**labels, **result} for result in (base, learned))
                cells.append({**labels, **compare(pairs)})
                by_course[course.name].extend(pairs)
                by_channel[channel_name].extend(pairs)
                by_noise[noise_m].extend(pairs)
                all_pairs.extend(pairs)
                if course.name.startswith("turn_90"):
                    turn90_pairs.extend(pairs)
        print(course.name, compare(by_course[course.name]), flush=True)

    args.out.mkdir(parents=True)
    write_csv(args.out / "episodes.csv", episodes)
    write_csv(args.out / "scenario_cells.csv", cells)
    summary = {
        "device": "cpu",
        "evaluation_split": "val",
        "evaluation_seeds": seeds,
        "frozen_fit": str(args.frozen_fit),
        "baseline_coefficients": CONSTANT_ACCELERATION_WEIGHTS,
        "learned_coefficients": fit["coefficients"],
        "scenario_cells": len(cells),
        "maneuvers": [course.name for course in COURSES],
        "channel_regimes": CHANNELS,
        "beacon_noise_std_m_per_axis": NOISE_LEVELS,
        "noise_applies_to": "beacon position only; odometry remains ideal",
        "overall": compare(all_pairs),
        "turn_90_combined": compare(turn90_pairs),
        "turn_90_nominal": next(cell for cell in cells if cell["course"] == "turn_90_mid"
                               and cell["channel"] == "bursts" and cell["noise_std_m"] == 0.0),
        "by_maneuver": {key: compare(pairs) for key, pairs in by_course.items()},
        "by_channel": {key: compare(pairs) for key, pairs in by_channel.items()},
        "by_noise": {key: compare(pairs) for key, pairs in by_noise.items()},
        "wall_seconds": round(perf_counter() - started, 3),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Overall", summary["overall"], flush=True)
    print("Nominal 90-degree turn at 7.5 s", summary["turn_90_nominal"], flush=True)


if __name__ == "__main__":
    main()
