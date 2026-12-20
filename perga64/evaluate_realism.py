"""Evaluate baselines and the hybrid under model-mismatch factors (P2 step 1, development seeds)."""

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from . import baselines, coverage_scenarios as extra
from . import evaluate_gate as gate, evaluate_restart_phase as restart
from .evaluate_kf_gate import make_lead
from .realism import FACTORS, RealisticWorld
from .splits import SPLITS

FEASIBLE = [c.name for c in extra.PATHS if c.name != "fast_straight"]


def rows_for(seeds):
    return baselines.manifest(FEASIBLE, extra.DELIVERY, extra.NOISES, seeds)


def world(row, offset, factor):
    return RealisticWorld(baselines.scenario(row, offset), FACTORS[factor], row["seed"] * 31 + offset)


def _base(args):
    row, offset, factor, policy = args
    w = world(row, offset, factor)
    return {**row, "offset_m": offset, "factor": factor,
            **baselines.rollout(w.scenario, policy, baselines.POLICY_PARAMS.get(policy, {}), world=w)}


def hybrid(rows, offset, factor, seed, estimator="kf_cv", runs=None):
    import os
    estimator = os.environ.get("PERGA_HYBRID_ESTIMATOR", estimator)
    models = gate.load_models((runs or restart.RUNS) / f"seed-{seed}")
    with (patch.object(gate, "world_from_row", lambda row: world(row, offset, factor)),
          patch.object(gate, "lead_target", make_lead(estimator))):
        res = gate.rollout(models, rows, 144, teacher_margin_m=0.01, stale_close_teacher=True,
                           filter_footprints=True, filter_network_inputs=True)
    return [{**r, "offset_m": offset, "factor": factor, "policy": f"hybrid_{estimator}_{seed}"} for r in res]


def hybrid_new(rows, offset, factor, run_dir: Path, label: str):
    """Hybrid with retrained 20-feature policies (train_kf.py): KF features and KF intercept."""
    import os
    from . import train_kf
    models = gate.load_models(run_dir)
    # Optional: PERGA_RKF_LEAD picks the forecast behind the intercept/selector, PERGA_RKF_FEAT the
    # forecast behind the 6 Kalman features (both default kf_cv, i.e. the original rkf).
    lead_est = os.environ.get("PERGA_RKF_LEAD", "kf_cv")
    feat_est = os.environ.get("PERGA_RKF_FEAT", "kf_cv")

    def trk(w, name):
        key = f"_trk_{name}"
        if not hasattr(w, key):
            setattr(w, key, train_kf.Tracker(name))
        return getattr(w, key)

    def lead(w, _p=None):
        from . import evaluate_intercept as intercept
        return intercept.lead_target(w, trk(w, lead_est).refresh(w))

    def tracker(w):
        return trk(w, feat_est)

    with (patch.object(gate, "world_from_row", lambda row: world(row, offset, factor)),
          patch.object(gate, "lead_target", lead),
          patch.object(train_kf, "tracker", tracker),
          patch.object(train_kf, "lead", lambda w, _p=None: intercept_lead(w, trk(w, feat_est))),
          patch.object(gate, "encode_history", train_kf.features)):
        res = gate.rollout(models, rows, 144, teacher_margin_m=0.01, stale_close_teacher=True,
                           filter_footprints=True, filter_network_inputs=True)
    return [{**r, "offset_m": offset, "factor": factor, "policy": label} for r in res]


def intercept_lead(w, tr):
    from . import evaluate_intercept as intercept
    return intercept.lead_target(w, tr.refresh(w))


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--factors", nargs="+", default=list(FACTORS))
    ap.add_argument("--policies", nargs="*", default=["velocity_2", "kf_cv", "imm", "oracle"])
    ap.add_argument("--hybrid-seeds", type=int, nargs="*", default=[64])
    ap.add_argument("--offsets", type=int, nargs="+", default=[3, 9])
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--new-models", nargs="*", default=[], help="label=run_dir pairs from train_kf.py")
    ap.add_argument("--seeds", type=int, nargs=2, default=None, metavar=("START", "STOP"),
                    help="episode seed range [START, STOP) instead of the validation split")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    import os; torch.set_num_threads(int(os.environ.get("PERGA_TORCH_THREADS", 1))); torch.use_deterministic_algorithms(True)
    rows = rows_for(list(range(*a.seeds)) if a.seeds else list(SPLITS["val"]))[::a.every]
    with Pool(a.workers) as pool:
        for factor in a.factors:
            for off in a.offsets:
                t0 = perf_counter()
                for pol in a.policies:
                    path = a.out / f"{factor}-{pol}-{off}m.csv"
                    if not path.exists():
                        res = pool.map(_base, [(r, off, factor, pol) for r in rows], chunksize=16)
                        write(path, res)
                import os
                tag = os.environ.get("PERGA_HYBRID_ESTIMATOR", "")
                for s in a.hybrid_seeds:
                    path = a.out / f"{factor}-hybrid{('_' + tag) if tag else ''}-{s}-{off}m.csv"
                    if not path.exists():
                        write(path, hybrid(rows, off, factor, s))
                for spec in a.new_models:
                    label, run_dir = spec.split("=", 1)
                    path = a.out / f"{factor}-{label}-{off}m.csv"
                    if not path.exists():
                        write(path, hybrid_new(rows, off, factor, Path(run_dir), label))
                print(factor, off, f"{perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
