"""Frozen hybrid selector with a Kalman (or other baseline) intercept forecast (P1 revision).

The checkpoints, selector, margin and fallback are those of evaluate_two_footprint_gate. Only the
intercept forecast shared by the geometric candidate and the selector score changes, so
`hybrid(kf_cv)` versus the `kf_cv` baseline in baselines.py measures what learned selection adds
on top of a stronger estimator.
"""

import argparse
import csv
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from . import baselines, coverage_scenarios as extra
from . import evaluate_gate as gate, evaluate_intercept as intercept, evaluate_restart_phase as restart
from .footprint import FootprintWorld


def make_lead(estimator_name: str):
    state: dict[int, tuple] = {}

    def lead(world: FootprintWorld, _prediction):
        key = id(world)
        est, seen, predict = state.get(key, (None, -1, None))
        if est is None or est["world"] is not world:
            est = {"world": world,
                   "filter": None if estimator_name == "velocity_2" else baselines.make_estimator(estimator_name)}
            seen = -1
        if world.cache and world.cache[-1].tick != seen:
            seen = world.cache[-1].tick
            if estimator_name == "velocity_2":
                predict = intercept.forecast(tuple(world.cache)[-2:], "velocity_2")
            else:
                est["filter"].update(world.cache[-1]); predict = est["filter"].predictor()
        state[key] = (est, seen, predict)
        return intercept.lead_target(world, predict)

    return lead


def run(out: Path, offset: int, seed: int, estimator: str, rows: list[dict] | None = None) -> list[dict]:
    rows = rows or baselines.manifest([c.name for c in extra.PATHS], extra.DELIVERY, extra.NOISES, list(extra.SEEDS))
    models = gate.load_models(restart.RUNS / f"seed-{seed}")
    with (patch.object(gate, "world_from_row", lambda row: FootprintWorld(baselines.scenario(row, offset))),
          patch.object(gate, "lead_target", make_lead(estimator))):
        result = gate.rollout(models, rows, 144, teacher_margin_m=0.01, stale_close_teacher=True,
                              filter_footprints=True, filter_network_inputs=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--offset", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--estimator", default="kf_cv")
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    rows = run(a.out, a.offset, a.seed, a.estimator)
    path = a.out / f"hybrid-{a.estimator}-{a.offset}m-{a.seed}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(a.estimator, a.offset, a.seed, sum(r["reunited"] for r in rows), len(rows), f"{perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
