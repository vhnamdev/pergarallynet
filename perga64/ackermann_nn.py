"""Neural baselines (LSTM end-to-end, KalmanNet) on the servo car, weights unchanged.

KalmanNet uses the car-aware geometric command of ackermann.py, like KF-CV and IMM. The LSTM outputs wheel
speeds; they go through the same feasibility projection as the PergaRallyNet policies and run directly
(no selector, no fallback). `--vehicle diff` must reproduce runs/nn-baselines/test.
"""

import argparse
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from . import ackermann as ack, baselines, evaluate_realism, nn_baselines as nnb
from .ackermann import Car, CarWorld


class DirectWorld(CarWorld):
    def step(self, command):
        self.drive(*ack.project(self.car, np.array([command.left_mps, command.right_mps])).tolist())


def job(args):
    path, rows, factor, off, kind, seed, car, root = args
    if path.exists():
        return path.name, None, 0.0
    torch.set_num_threads(1); t0 = perf_counter()
    file = root / f"{kind}-seed-{seed}" / f"{kind}.pt"
    model = nnb.LSTMPolicy() if kind == "lstm" else nnb.KalmanNetCore()
    model.load_state_dict(torch.load(file, weights_only=True)); model.eval()
    if kind == "lstm":
        make = evaluate_realism.world if car is None else (lambda r, o, f: DirectWorld(
            baselines.scenario(r, o), nnb.FACTORS[f], r["seed"] * 31 + o, car))
        with patch.object(evaluate_realism, "world", make):
            res = nnb.rollout_policy(model, rows, off, factor)
    else:
        orig = baselines.make_estimator
        with patch.object(baselines, "make_estimator",
                          lambda n, p=None: nnb.KalmanNetEstimator(model) if n == "kalmannet" else orig(n, p)):
            res = ack.rollout(rows, ack.make_factory(car, off, factor), "kalmannet", None, car)
        res = [{**r, "offset_m": off, "factor": factor} for r in res]
    nnb.write(path, res)
    return path.name, 100 * np.mean([r["reunited"] for r in res]), perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vehicle", choices=("car", "diff"), default="car")
    ap.add_argument("--kinds", nargs="+", default=["lstm", "kalmannet"])
    ap.add_argument("--inits", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--factors", nargs="+", default=["ideal", "delay", "outliers", "ge_loss", "drift_50", "all"])
    ap.add_argument("--seeds", type=int, nargs=2, default=[6000, 6030])
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    car = None if a.vehicle == "diff" else Car(); root = Path(__file__).parent / "runs/nn-baselines"
    a.out.mkdir(parents=True, exist_ok=True); rows = evaluate_realism.rows_for(list(range(*a.seeds)))[::a.every]
    jobs = [(a.out / f"{f}-{k}_{i}-{o}m.csv", rows, f, o, k, i, car, root)
            for i in a.inits for k in a.kinds for f in a.factors for o in (3, 9)]
    with get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for name, rate, sec in pool.imap_unordered(job, jobs, chunksize=1):
            print(name, "cached" if rate is None else f"{rate:.2f}% {sec:.0f}s", flush=True)


if __name__ == "__main__":
    main()
