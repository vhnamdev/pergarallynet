"""Kalman baseline that discards anomalous beacons (innovation gating) and restarts after repeated rejections.

A received beacon whose normalized innovation squared (NIS) exceeds 9.21 (99% chi-square, 2 dof; the
threshold that triggers PergaRallyNet's learned forecaster) is thrown away and the filter keeps coasting.
After `n` consecutive rejections the filter restarts:
  accept  use the n-th beacon in a normal update
  latest  new filter from the newest beacon (zero initial velocity, as at the start of an episode)
  replay  new filter run over the n rejected beacons, so the new velocity is estimated from them
n=0: never restart. nis=inf: plain KF-CV. The steering command is the one used by every other baseline.

Policy string: rej:<n>:<mode>:<q>[:<nis>[:<r>]], e.g. rej:2:replay:0.002
"""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np

from . import ackermann as ack, baselines, train_kf
from .evaluate_realism import rows_for, world as diff_world, write
from .simulation import DT

NIS_99 = 9.21
FACTORS = ["ideal", "delay", "outliers", "ge_loss", "drift_50", "all"]


class RejectingKF:
    def __init__(self, n: int, mode: str, q: float, nis: float = NIS_99,
                 r: float = baselines.MEAS_STD_M):
        self.n, self.mode, self.q, self.nis, self.r = n, mode, q, nis, r
        self.kf = baselines.KalmanCV(q, r)
        self.rejected = []
        self.rejections = self.restarts = 0

    def _nis(self, mark):
        kf = self.kf
        dt = (mark.tick - kf.tick) * DT
        F = kf._F(dt)
        P = F @ kf.P @ F.T + kf._Q(dt)
        v = np.array([mark.x_m, mark.y_m]) - (F @ kf.x)[:2]
        return float(v @ np.linalg.solve(P[:2, :2] + kf.r ** 2 * np.eye(2), v))

    def update(self, mark):
        if self.kf.x is None or self._nis(mark) <= self.nis:
            self.rejected = []
            self.kf.update(mark)
            return
        self.rejections += 1
        self.rejected.append(mark)
        if self.n and len(self.rejected) >= self.n:
            self.restarts += 1
            if self.mode != "accept":
                self.kf = baselines.KalmanCV(self.q, self.r)
            for m in self.rejected if self.mode == "replay" else [mark]:
                self.kf.update(m)
            self.rejected = []

    def predictor(self):
        return self.kf.predictor()


_make = baselines.make_estimator


def make_estimator(name, params=None):
    if not name.startswith("rej:"):
        return _make(name, params)
    _, n, mode, q, *nis = name.split(":")
    return RejectingKF(int(n), mode, float(q), *map(float, nis))


baselines.make_estimator = make_estimator      # train_kf.Tracker and baselines.rollout both look it up here


def job(args):
    path, rows, factor, off, policy, car = args
    t0 = perf_counter()
    if car is None:
        res = [{**r, **baselines.rollout((w := diff_world(r, off, factor)).scenario, policy, {}, world=w)} for r in rows]
    else:
        res = ack.rollout(rows, ack.make_factory(car, off, factor), policy, None, car)
    res = [{**r, "offset_m": off, "factor": factor, "policy": policy} for r in res]
    if path is not None:
        write(path, res)
    ok = np.array([r["reunited"] for r in res], float)
    sec = np.array([r["seconds"] if r["reunited"] else 75.0 for r in res])
    return policy, factor, off, 100 * ok.mean(), sec.mean(), perf_counter() - t0


def sweep(policies, rows, factors, workers, car=None):
    """Mean reunion rate and bounded time over factor x offset cells, best first."""
    jobs = [(None, rows, f, o, p, car) for p in policies for f in factors for o in (3, 9)]
    cells = {p: {} for p in policies}
    with get_context("spawn").Pool(workers) as pool:
        for p, f, o, ok, sec, _ in pool.imap_unordered(job, jobs, chunksize=1):
            cells[p][f"{f}/{o}"] = (ok, sec)
    out = [{"policy": p, "rate": float(np.mean([v[0] for v in c.values()])),
            "seconds": float(np.mean([v[1] for v in c.values()])), "cells": c} for p, c in cells.items()]
    return sorted(out, key=lambda r: (-r["rate"], r["seconds"]))


def grid():
    qs = (0.0005, 0.002, 0.008)
    return [f"rej:{n}:{m}:{q}" for q in qs for n in (2, 3, 4) for m in ("accept", "latest", "replay")] + \
        [f"rej:0:none:{q}" for q in qs] + [f"rej:0:none:{q}:inf" for q in qs]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("tune", "run"))
    ap.add_argument("--out", type=Path, required=True, help="tune: JSON file; run: folder")
    ap.add_argument("--policies", nargs="+", help="run: label=policy pairs; tune: policies (default: full grid)")
    ap.add_argument("--vehicle", choices=("car", "diff"), default="diff")
    ap.add_argument("--factors", nargs="+", default=FACTORS)
    ap.add_argument("--seeds", type=int, nargs=2, default=[1000, 1024])
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    car = ack.Car() if a.vehicle == "car" else None
    rows = rows_for(list(range(*a.seeds)))[::a.every]
    if a.mode == "tune":
        res = sweep(a.policies or grid(), rows, a.factors, a.workers, car)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"seeds": a.seeds, "every": a.every, "rows": len(rows), "results": res}, indent=1))
        for r in res:
            print(f"{r['policy']:26s}{r['rate']:7.2f}% {r['seconds']:6.2f}s  " +
                  " ".join(f"{k}={v[0]:.1f}" for k, v in sorted(r["cells"].items())), flush=True)
        return
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for spec in a.policies:
        label, policy = spec.split("=")
        jobs += [(p, rows, f, o, policy, car) for f in a.factors for o in (3, 9)
                 if not (p := a.out / f"{f}-{label}-{o}m.csv").exists()]
    with get_context("spawn").Pool(a.workers) as pool:
        for policy, f, o, ok, sec, dt in pool.imap_unordered(job, jobs, chunksize=1):
            print(policy, f, o, f"{ok:.2f}% {sec:.2f}s ({dt:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
