"""Remaining classical baselines on the servo car: two-footprint geometry and proportional navigation.

velocity_2: constant velocity through the two newest marks, with the shared car-aware geometric command.
pn: the turn rate of baselines.PN (unchanged gains) on the KF-CV position. The car keeps moving while it
    turns, and uses the shared geometric manoeuvre when the target is outside its forward reach.
"""

import argparse
from math import hypot
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from . import ackermann as ack, baselines, evaluate_intercept as intercept, train_kf
from .ackermann import Car
from .evaluate_realism import rows_for, write
from .footprint import ARRIVAL_RADIUS_M, Footprint
from .simulation import DT, WHEELBASE_M as TRACK_M


class TwoMarks(train_kf.Tracker):
    def __init__(self, _name):
        self.seen, self.predict = -1, None

    def refresh(self, world):
        if world.cache and world.cache[-1].tick != self.seen:
            self.seen = world.cache[-1].tick
            self.predict = intercept.forecast(tuple(world.cache)[-2:], "velocity_2")
        return self.predict if world.cache else None


def pn_command(car, law, target, heading, gear):
    wheels = law(target.forward_m, target.left_m, heading)
    dist = hypot(target.forward_m, target.left_m)
    if dist <= ARRIVAL_RADIUS_M:
        return 0.0, 0.0
    xy = np.array([[target.forward_m, target.left_m]])
    _, first, side = ack.plan(car, xy[:, 0], xy[:, 1], np.array([gear]))
    if first[0] < 0 or (side[0] * target.left_m < 0 and abs(target.left_m) > 0.02 * dist):
        return ack.geometric(car, xy, np.array([gear]))[0].tolist()
    return min(law.cruise, 0.9 * dist), (wheels.right_mps - wheels.left_mps) / TRACK_M


def pn_rollout(row, world, car):
    w, tr = world, train_kf.Tracker("kf_cv")
    p = baselines.DEFAULTS["pn"]; law = baselines.PN(p["pn_gain"], p["pn_k"])
    closest, reverse, shifts = w.distance_m, 0, 0
    while not w.done:
        w.observe(); predict = tr.refresh(w); v = omega = 0.0
        if predict is not None:
            t = w.relative_target(Footprint(w.tick, *predict(w.tick)))
            v, omega = pn_command(car, law, t, w.pose.heading_rad - w.scenario.initial_pose.heading_rad, w.gear)
        old = w.gear; w.drive(v, omega)
        reverse += v < -1e-3; shifts += w.gear != old; closest = min(closest, w.distance_m)
    return {**row, "reunited": w.reunited, "seconds": round(w.tick * DT, 1), "closest_m": round(closest, 4),
            "reverse_steps": reverse, "gear_changes": shifts}


def pn_batch(rows, worlds, car):
    """pn_rollout for many episodes in lockstep; only the path planner is batched, so results are the same."""
    p = baselines.DEFAULTS["pn"]; n = len(worlds)
    laws = [baselines.PN(p["pn_gain"], p["pn_k"]) for _ in worlds]
    trackers = [train_kf.Tracker("kf_cv") for _ in worlds]
    closest = [w.distance_m for w in worlds]; reverse, shifts = [0] * n, [0] * n
    active = [i for i, w in enumerate(worlds) if not w.done]
    while active:
        commands, ask = {}, []
        for i in active:
            w = worlds[i]; w.observe(); predict = trackers[i].refresh(w); commands[i] = (0.0, 0.0)
            if predict is None:
                continue
            t = w.relative_target(Footprint(w.tick, *predict(w.tick)))
            wheels = laws[i](t.forward_m, t.left_m, w.pose.heading_rad - w.scenario.initial_pose.heading_rad)
            dist = hypot(t.forward_m, t.left_m)
            if dist > ARRIVAL_RADIUS_M:
                ask.append((i, t.forward_m, t.left_m, dist, wheels))
        if ask:
            xy = np.array([[q[1], q[2]] for q in ask]); gear = np.array([worlds[q[0]].gear for q in ask])
            _, first, side = ack.plan(car, xy[:, 0], xy[:, 1], gear)
            left, dist = xy[:, 1], np.array([q[3] for q in ask])
            shared = (first < 0) | ((side * left < 0) & (np.abs(left) > 0.02 * dist))
            if shared.any():
                for j, c in zip(np.flatnonzero(shared), ack.geometric(car, xy[shared], gear[shared])):
                    commands[ask[j][0]] = tuple(c.tolist())
            for j in np.flatnonzero(~shared):
                i, _, _, d, wheels = ask[j]
                commands[i] = min(laws[i].cruise, 0.9 * d), (wheels.right_mps - wheels.left_mps) / TRACK_M
        for i in active:
            w = worlds[i]; v, omega = commands[i]; old = w.gear; w.drive(v, omega)
            reverse[i] += v < -1e-3; shifts[i] += w.gear != old; closest[i] = min(closest[i], w.distance_m)
        active = [i for i in active if not worlds[i].done]
    return [{**row, "reunited": w.reunited, "seconds": round(w.tick * DT, 1), "closest_m": round(closest[i], 4),
             "reverse_steps": reverse[i], "gear_changes": shifts[i]} for i, (row, w) in enumerate(zip(rows, worlds))]


def job(args):
    path, rows, factor, off, policy, car = args
    if path.exists():
        return path.name, None, 0.0
    t0 = perf_counter(); make = ack.make_factory(car, off, factor)
    if policy == "pn":
        res = []
        for k in range(0, len(rows), 400):
            res += pn_batch(rows[k:k + 400], [make(r) for r in rows[k:k + 400]], car)
    else:
        with patch.object(train_kf, "Tracker", TwoMarks):
            res = ack.rollout(rows, make, "velocity_2", None, car)
    write(path, [{**r, "offset_m": off, "factor": factor, "policy": policy} for r in res])
    return path.name, 100 * np.mean([r["reunited"] for r in res]), perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vehicle", choices=("car", "diff"), default="car")
    ap.add_argument("--policies", nargs="+", default=["velocity_2", "pn"])
    ap.add_argument("--factors", nargs="+", default=["ideal", "delay", "outliers", "ge_loss", "drift_50", "all"])
    ap.add_argument("--seeds", type=int, nargs=2, default=[6000, 6030])
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    car = None if a.vehicle == "diff" else Car()
    a.out.mkdir(parents=True, exist_ok=True); rows = rows_for(list(range(*a.seeds)))[::a.every]
    jobs = [(a.out / f"{f}-{p}-{o}m.csv", rows, f, o, p, car) for p in a.policies for f in a.factors for o in (3, 9)]
    with get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for name, rate, sec in pool.imap_unordered(job, jobs, chunksize=1):
            print(name, "cached" if rate is None else f"{rate:.2f}% {sec:.0f}s", flush=True)


if __name__ == "__main__":
    main()
