"""Analyze the locked final test (runs/final-10init/test): paired bootstrap of the final model vs baselines.

Bootstrap resamples episode seeds and initializations (two-level, 10k draws). The difference is
the per-episode mean over inits of (model - baseline), in percentage points of reunion rate and in
seconds (timeouts count as 75 s). Superiority p-values are one-sided bootstrap p-values,
Holm-corrected over factor x offset cells for each comparison.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

FACTORS = ["ideal", "delay", "outliers", "ge_loss", "drift_50", "all"]
OFFSETS = [3, 9]
KEY = ("course", "channel", "noise_std_m", "seed")


def load(path):
    out = {}
    for r in csv.DictReader(path.open()):
        ok = r["reunited"] in ("True", "true", "1")
        out[tuple(r[k] for k in KEY)] = (float(ok), float(r["seconds"]) if ok else 75.0)
    return out


def matrix(d, factor, off, label, inits):
    """Return keys and arrays [episodes, inits] of success and time (inits=None: a baseline)."""
    if inits is None:
        m = load(d / f"{factor}-{label}-{off}m.csv")
        keys = sorted(m)
        return keys, np.array([[m[k][0]] for k in keys]), np.array([[m[k][1]] for k in keys])
    ms = [load(d / f"{factor}-{label}_{i}-{off}m.csv") for i in inits]
    keys = sorted(ms[0])
    return keys, np.array([[m[k][0] for m in ms] for k in keys]), np.array([[m[k][1] for m in ms] for k in keys])


def boot(a, b, seeds, rng, n=10000):
    """a: [E, I] model, b: [E, 1] baseline. Resample seeds (clusters) and inits."""
    uniq = np.unique(seeds)
    idx = {s: np.flatnonzero(seeds == s) for s in uniq}
    I = a.shape[1]
    stats = np.empty(n)
    for k in range(n):
        ss = rng.choice(uniq, len(uniq))
        rows = np.concatenate([idx[s] for s in ss])
        cols = rng.integers(0, I, I)
        stats[k] = (a[np.ix_(rows, cols)].mean(1) - b[rows, 0]).mean()
    return stats


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=Path(__file__).parent / "runs/final-10init/test")
    ap.add_argument("--inits", type=int, nargs="+", default=list(range(1, 11)))
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    comparisons = [("final", "kf_cv"), ("final", "imm"), ("final", "pn"), ("final", "velocity_2"),
                   ("rkf", "kf_cv"), ("final", "rkf")]
    table, result = defaultdict(dict), {}
    for factor in FACTORS:
        for off in OFFSETS:
            cell = f"{factor}/{off}m"
            for lab in ("velocity_2", "kf_cv", "imm", "pn", "oracle"):
                try:
                    _, s, t = matrix(a.dir, factor, off, lab, None)
                    table[cell][lab] = (100 * s.mean(), t.mean())
                except FileNotFoundError:
                    pass
            for lab in ("final", "rkf"):
                keys, s, t = matrix(a.dir, factor, off, lab, a.inits)
                per_init = 100 * s.mean(0)
                table[cell][lab] = (100 * s.mean(), t.mean(), float(per_init.min()), float(per_init.max()))
            for m, b in comparisons:
                ka, sa, ta = matrix(a.dir, factor, off, m, a.inits)
                if b in ("final", "rkf"):
                    kb, sb, tb = matrix(a.dir, factor, off, b, a.inits)
                    sb, tb = sb.mean(1, keepdims=True), tb.mean(1, keepdims=True)
                else:
                    kb, sb, tb = matrix(a.dir, factor, off, b, None)
                assert ka == kb, (cell, m, b)
                seeds = np.array([k[3] for k in ka])
                bs = boot(sa, sb, seeds, rng, 4000) * 100
                bt = boot(ta, tb, seeds, rng, 2000)
                d = float((sa.mean(1) - sb[:, 0]).mean() * 100)
                result[(m, b, cell)] = {
                    "diff_pp": d, "ci_pp": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                    "p_superior": float((np.sum(bs <= 0) + 1) / (len(bs) + 1)),
                    "noninferior_-0.5pp": bool(np.percentile(bs, 2.5) > -0.5),
                    "diff_s": float((ta.mean(1) - tb[:, 0]).mean()),
                    "ci_s": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]}
    for m, b in comparisons:
        cells = [k for k in result if k[0] == m and k[1] == b]
        adj = holm(np.array([result[k]["p_superior"] for k in cells]))
        for k, p in zip(cells, adj):
            result[k]["p_holm"] = float(p)
    out = {"table": table, "comparisons": {f"{m}_vs_{b}:{c}": v for (m, b, c), v in result.items()}}
    (a.dir.parent / "summary.json").write_text(json.dumps(out, indent=1))
    labs = ["velocity_2", "imm", "pn", "kf_cv", "rkf", "final", "oracle"]
    print("cell".ljust(14) + "".join(l.rjust(10) for l in labs))
    for cell, row in table.items():
        print(cell.ljust(14) + "".join((f"{row[l][0]:10.2f}" if l in row else " " * 10) for l in labs))
    print()
    for (m, b, c), v in result.items():
        print(f"{m} vs {b} {c}: {v['diff_pp']:+.2f} pp [{v['ci_pp'][0]:+.2f},{v['ci_pp'][1]:+.2f}] "
              f"p_holm={v['p_holm']:.4f} NI={v['noninferior_-0.5pp']} dt={v['diff_s']:+.2f}s "
              f"[{v['ci_s'][0]:+.2f},{v['ci_s'][1]:+.2f}]")


if __name__ == "__main__":
    main()
