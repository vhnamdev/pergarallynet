"""Closed-loop validation with constant-velocity and learned linear footprint forecasts."""

import argparse
from collections.abc import Callable, Sequence
import csv
from dataclasses import replace
import json
from math import hypot
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Literal

import numpy as np

from .footprint import BEACON_TICKS, MAX_AGE_TICKS, Footprint, FootprintScenario, FootprintWorld, reference
from .footprint_filter import smooth_footprints
from .simulation import DT, EPISODE_TICKS
from .splits import SPLITS

Mode = Literal["latest", "velocity_2", "line_3", "constant_acceleration", "learned_linear_3"]
Predict = Callable[[int], tuple[float, float]]
MAX_FORECAST_TICKS = 240
MAX_LEAD_TICKS = 100
LEAD_STEP_TICKS = 5
CHASE_SPEED_MPS = 0.42
FIT_HORIZONS_TICKS = (10, 20, 30, 50, 75, 100, 125, 150, 175, 200, 240)
RIDGE = 0.01
CONSTANT_ACCELERATION_WEIGHTS = (1.0, 1.0, 1.0)


def velocity(start: Footprint, end: Footprint) -> tuple[float, float]:
    seconds = (end.tick - start.tick) * DT
    return (end.x_m - start.x_m) / seconds, (end.y_m - start.y_m) / seconds


def feature_axes(history: Sequence[Footprint]) -> tuple[tuple[float, float, float], ...]:
    a, b, c = history[-3:]
    previous = velocity(a, b)
    recent = velocity(b, c)
    acceleration_scale = 2 / ((c.tick - a.tick) * DT)
    half_interval = (c.tick - b.tick) * DT / 2
    axes = []
    for old, new in zip(previous, recent, strict=True):
        accel = (new - old) * acceleration_scale
        axes.append((new, half_interval * accel, 0.5 * accel))
    return tuple(axes)


def received_marks(scenario: FootprintScenario) -> tuple[Footprint, ...]:
    world = FootprintWorld(scenario)
    return tuple(Footprint(tick, *world.odometry_position(*scenario.beacon_position(tick)))
                 for tick in range(0, EPISODE_TICKS, BEACON_TICKS)
                 if scenario.beacon_available(tick))


def fit_linear(train_scenarios: Sequence[FootprintScenario]) -> tuple[tuple[float, ...], int]:
    """Fit shared x/y coefficients on train group tracks, using only received past beacons."""
    rows, labels = [], []
    for scenario in train_scenarios:
        world = FootprintWorld(scenario)
        marks = received_marks(scenario)
        for index in range(2, len(marks)):
            history = marks[index - 2:index + 1]
            mark = history[-1]
            if mark.tick - history[0].tick >= MAX_AGE_TICKS:
                continue
            axes = feature_axes(history)
            for horizon in FIT_HORIZONS_TICKS:
                if mark.tick + horizon >= EPISODE_TICKS:
                    continue
                h = horizon * DT
                future = world.odometry_position(*scenario.group_position(mark.tick + horizon))
                for (speed, correction, curvature), end, start in zip(
                    axes, future, (mark.x_m, mark.y_m), strict=True
                ):
                    rows.append((h * speed, h * correction, h * h * curvature))
                    labels.append(end - start)

    matrix = np.asarray(rows)
    target = np.asarray(labels)
    # Ridge as augmented least squares. Both coordinate axes share the same fit.
    regularized = np.vstack((matrix, np.sqrt(RIDGE) * np.eye(matrix.shape[1])))
    coefficients, *_ = np.linalg.lstsq(regularized, np.r_[target, np.zeros(3)], rcond=None)
    return tuple(float(value) for value in coefficients), len(rows)


def forecast(history: Sequence[Footprint], mode: Mode, weights: tuple[float, ...] = ()) -> Predict:
    mark = history[-1]
    if mode == "latest" or len(history) == 1:
        return lambda _: (mark.x_m, mark.y_m)
    if mode in ("constant_acceleration", "learned_linear_3") and len(history) >= 3:
        if mode == "constant_acceleration":
            weights = CONSTANT_ACCELERATION_WEIGHTS
        axes = feature_axes(history)
        vx, vy = (weights[0] * axis[0] + weights[1] * axis[1] for axis in axes)
        ax, ay = (weights[2] * axis[2] for axis in axes)
    elif mode == "line_3" and len(history) >= 3:
        recent = history[-3:]
        midpoint = mean(point.tick for point in recent)
        times = [(point.tick - midpoint) * DT for point in recent]
        denominator = sum(t * t for t in times)
        vx = sum(t * (point.x_m - mark.x_m) for t, point in zip(times, recent, strict=True)) / denominator
        vy = sum(t * (point.y_m - mark.y_m) for t, point in zip(times, recent, strict=True)) / denominator
        ax = ay = 0.0
    else:
        vx, vy = velocity(history[-2], mark)
        ax = ay = 0.0

    def predict(tick: int) -> tuple[float, float]:
        h = max(0, min(MAX_FORECAST_TICKS, tick - mark.tick)) * DT
        return mark.x_m + vx * h + ax * h * h, mark.y_m + vy * h + ay * h * h

    return predict


def lead_target(world: FootprintWorld, predict: Predict) -> Footprint:
    """Find the earliest forecast point reachable at a conservative chase speed."""
    rover_x, rover_y = world.odometry_position(world.pose.x_m, world.pose.y_m)
    for lead in range(0, MAX_LEAD_TICKS + 1, LEAD_STEP_TICKS):
        x, y = predict(world.tick + lead)
        if hypot(x - rover_x, y - rover_y) <= CHASE_SPEED_MPS * lead * DT:
            break
    # If the horizon is too short, chase its farthest forecast and replan next tick.
    return Footprint(world.cache[-1].tick, x, y)


def rollout(scenario: FootprintScenario, mode: Mode, weights: tuple[float, ...] = (), *,
            filter_footprints: bool = False) -> dict:
    world = FootprintWorld(scenario)
    closest = world.distance_m
    traveled = 0.0
    prediction: Predict | None = None
    previous_history: tuple[Footprint, ...] = ()
    while not world.done:
        observation = world.observe()
        observed = tuple(world.cache)
        history = observed if filter_footprints else observed[-3:]
        if history != previous_history:
            points = smooth_footprints(history) if filter_footprints else history
            prediction = forecast(points, mode, weights) if points else None
            previous_history = history
        if prediction is not None and mode != "latest":
            observation = replace(observation, target=world.relative_target(lead_target(world, prediction)))
        applied = world.step(reference(observation))
        traveled += abs(applied.left_mps + applied.right_mps) * DT / 2
        closest = min(closest, world.distance_m)
    return {
        "policy": mode, "seed": scenario.channel.seed, "reunited": world.reunited,
        "seconds": round(world.tick * DT, 1), "traveled_m": traveled, "closest_m": closest,
        "beacons": world.beacons_received,
    }


def summarize(rows: list[dict]) -> dict:
    wins = [row for row in rows if row["reunited"]]
    return {
        "reunited": len(wins), "episodes": len(rows),
        "mean_capped_seconds": mean(row["seconds"] for row in rows),
        "mean_success_seconds": mean(row["seconds"] for row in wins) if wins else None,
        "mean_success_distance_m": mean(row["traveled_m"] for row in wins) if wins else None,
        "mean_closest_m": mean(row["closest_m"] for row in rows),
    }


def forecast_benchmark(scenarios: Sequence[FootprintScenario], modes: Sequence[Mode],
                       weights: tuple[float, ...]) -> dict:
    errors = {mode: [] for mode in modes}
    for scenario in scenarios:
        world = FootprintWorld(scenario)
        marks = received_marks(scenario)
        for now in range(0, EPISODE_TICKS - BEACON_TICKS, 10):
            history = [mark for mark in marks if 0 <= now - mark.tick < MAX_AGE_TICKS][-3:]
            if len(history) < 3:
                continue
            future_tick = now + BEACON_TICKS
            gx, gy = world.odometry_position(*scenario.group_position(future_tick))
            for mode in modes:
                x, y = forecast(history, mode, weights)(future_tick)
                errors[mode].append(hypot(x - gx, y - gy))
    return {
        "seconds_ahead": BEACON_TICKS * DT,
        "shared_snapshots": len(errors[modes[0]]),
        "mean_error_m": {mode: mean(values) for mode, values in errors.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output directory")
    started = perf_counter()
    validation = [FootprintScenario.from_seed(seed) for seed in SPLITS["val"]]
    results = {}
    for mode in ("latest", "velocity_2", "line_3"):
        results[mode] = [rollout(scenario, mode) for scenario in validation]
        print(mode, summarize(results[mode]), flush=True)

    train = [FootprintScenario.from_seed(seed) for seed in SPLITS["train"]]
    weights, fit_rows = fit_linear(train)
    results["learned_linear_3"] = [rollout(s, "learned_linear_3", weights) for s in validation]
    print("learned_linear_3", summarize(results["learned_linear_3"]), flush=True)
    print("Linear coefficients", weights, flush=True)

    pairs = list(zip(results["velocity_2"], results["learned_linear_3"], strict=True))
    metadata = {
        "device": "cpu",
        "fit_seeds": list(SPLITS["train"]),
        "evaluation_seeds": list(SPLITS["val"]),
        "fit_coordinate_rows": fit_rows,
        "coefficients": dict(zip(("velocity", "midpoint_correction", "curvature"), weights, strict=True)),
        "lead_limit_seconds": MAX_LEAD_TICKS * DT,
        "forecast_limit_seconds_since_latest_mark": MAX_FORECAST_TICKS * DT,
        "chase_speed_mps": CHASE_SPEED_MPS,
        "wall_seconds": round(perf_counter() - started, 3),
        "validation": {mode: summarize(rows) for mode, rows in results.items()},
        "forecast_benchmark": forecast_benchmark(validation, tuple(results), weights),
        "paired_2_vs_learned": {
            "both": sum(a["reunited"] and b["reunited"] for a, b in pairs),
            "only_velocity_2": sum(a["reunited"] and not b["reunited"] for a, b in pairs),
            "only_learned_linear_3": sum(b["reunited"] and not a["reunited"] for a, b in pairs),
            "neither": sum(not a["reunited"] and not b["reunited"] for a, b in pairs),
        },
    }
    args.out.mkdir(parents=True)
    rows = [row for outcomes in results.values() for row in outcomes]
    with (args.out / "validation.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
