"""PergaRallyNet (10 inits, locked test) vs the neural baselines of nn_baselines.py (3 inits each).

Paired over episode seeds; the bootstrap resamples episode seeds (clusters) and, independently,
the initializations of each side (10k draws). Holm across factor x offset cells per comparison.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .analyze_final import FACTORS, OFFSETS, holm, load

HERE = Path(__file__).parent
FINAL = HERE / "runs/final-10init/test"


def mat(d, factor, off, label, inits):
    if inits is None:
        m = load(d / f"{factor}-{label}-{off}m.csv"); keys = sorted(m)
        return keys, np.array([[m[k][0]] for k in keys]), np.array([[m[k][1]] for k in keys])
    ms = [load(d / f"{factor}-{label}_{i}-{off}m.csv") for i in inits]; keys = sorted(ms[0])
    return keys, np.array([[m[k][0] for m in ms] for k in keys]), np.array([[m[k][1] for m in ms] for k in keys])


def boot(a, b, seeds, rng, n):
    uniq = np.unique(seeds); idx = {s: np.flatnonzero(seeds == s) for s in uniq}
    out = np.empty(n)
    for k in range(n):
        rows = np.concatenate([idx[s] for s in rng.choice(uniq, len(uniq))])
        ca = rng.integers(0, a.shape[1], a.shape[1]); cb = rng.integers(0, b.shape[1], b.shape[1])
        out[k] = (a[np.ix_(rows, ca)].mean(1) - b[np.ix_(rows, cb)].mean(1)).mean()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=HERE / "runs/nn-baselines/test")
    ap.add_argument("--inits", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--draws", type=int, default=10000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    sources = {"final": (FINAL, list(range(1, 11))), "kf_cv": (FINAL, None),
               "lstm": (a.dir, a.inits), "kalmannet": (a.dir, a.inits)}
    table, res = {}, {}
    for f in FACTORS:
        for o in OFFSETS:
            cell = f"{f}/{o}m"; data = {}
            for lab, (d, ini) in sources.items():
                data[lab] = mat(d, f, o, lab, ini)
            table[cell] = {lab: (100 * v[1].mean(), v[2].mean()) for lab, v in data.items()}
            for m, b in (("final", "lstm"), ("final", "kalmannet"), ("kalmannet", "kf_cv"), ("lstm", "kf_cv")):
                ka, sa, ta = data[m]; kb, sb, tb = data[b]
                assert ka == kb
                seeds = np.array([k[3] for k in ka])
                bs = boot(sa, sb, seeds, rng, a.draws) * 100; bt = boot(ta, tb, seeds, rng, a.draws // 2)
                res[(m, b, cell)] = {"diff_pp": float((sa.mean(1) - sb.mean(1)).mean() * 100),
                                     "ci_pp": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                     "p_superior": float((np.sum(bs <= 0) + 1) / (len(bs) + 1)),
                                     "diff_s": float((ta.mean(1) - tb.mean(1)).mean()),
                                     "ci_s": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]}
    for m, b in {(k[0], k[1]) for k in res}:
        cells = [k for k in res if k[:2] == (m, b)]
        for k, p in zip(cells, holm(np.array([res[k]["p_superior"] for k in cells]))):
            res[k]["p_holm"] = float(p)
    labs = list(sources)
    lines = ["cell".ljust(14) + "".join(l.rjust(11) for l in labs)]
    for cell, row in table.items():
        lines.append(cell.ljust(14) + "".join(f"{row[l][0]:11.2f}" for l in labs))
    lines.append("")
    lines.append("mean bounded time, s")
    for cell, row in table.items():
        lines.append(cell.ljust(14) + "".join(f"{row[l][1]:11.2f}" for l in labs))
    lines.append("")
    for (m, b, c), v in sorted(res.items()):
        lines.append(f"{m} vs {b} {c}: {v['diff_pp']:+.2f} pp [{v['ci_pp'][0]:+.2f},{v['ci_pp'][1]:+.2f}] "
                     f"p_holm={v['p_holm']:.4f} dt={v['diff_s']:+.2f}s [{v['ci_s'][0]:+.2f},{v['ci_s'][1]:+.2f}]")
    text = "\n".join(lines)
    (a.dir.parent / "summary.txt").write_text(text + "\n")
    (a.dir.parent / "summary.json").write_text(json.dumps({"table": table, "comparisons": {f"{m}_vs_{b}:{c}": v for (m, b, c), v in res.items()}}, indent=1))
    print(text)


if __name__ == "__main__":
    main()
