"""Does depth or recurrence matter once the Kalman-state inputs are removed?

Compares, on the locked test (inits 1-3; ideal, outliers, all; +3/+9 m):
  nokf      64 layers + GRU, Kalman inputs zeroed (ablation e)
  d4nokf    4 layers (shallow GRU), Kalman inputs zeroed
  mlp64nokf 64 layers without recurrence, Kalman inputs zeroed
and, for reference, the full model and d4 / mlp64 with Kalman inputs.
Paired bootstrap over episode seeds and the three shared inits (4,000 draws).
"""

from pathlib import Path

import numpy as np

from .analyze_final import load

HERE = Path(__file__).parent
MAIN = HERE / "runs/final-10init/test"
EXTRA = HERE / "runs/ablation-arch/test-extra"
INITS = (1, 2, 3)
CELLS = [(f, o) for f in ("ideal", "outliers", "all") for o in (3, 9)]


def mat(label, f, o):
    d = EXTRA if label.endswith("nokf") and label != "nokf" else MAIN
    ms = [load(d / f"{f}-{label}_{i}-{o}m.csv") for i in INITS]
    keys = sorted(ms[0])
    return keys, np.array([[m[k][0] for m in ms] for k in keys]), np.array([[m[k][1] for m in ms] for k in keys])


def boot(a, b, seeds, rng, n=4000):
    uniq = np.unique(seeds); idx = {s: np.flatnonzero(seeds == s) for s in uniq}; out = np.empty(n)
    for k in range(n):
        rows = np.concatenate([idx[s] for s in rng.choice(uniq, len(uniq))]); cols = rng.integers(0, 3, 3)
        out[k] = (a[np.ix_(rows, cols)] - b[np.ix_(rows, cols)]).mean()
    return out


def main():
    rng = np.random.default_rng(0)
    labs = ["final", "d4", "mlp64", "nokf", "d4nokf", "mlp64nokf"]
    lines = ["Reunion % (inits 1-3) / mean capped time s",
             "cell".ljust(12) + "".join(l.rjust(16) for l in labs)]
    data = {}
    for f, o in CELLS:
        row = f"{f}/{o}m".ljust(12)
        for l in labs:
            data[(l, f, o)] = mat(l, f, o)
            _, s, t = data[(l, f, o)]
            row += f"{100 * s.mean():8.2f} /{t.mean():6.2f}"
        lines.append(row)
    lines.append("")
    for a_, b_ in (("d4nokf", "nokf"), ("mlp64nokf", "nokf"), ("d4", "final"), ("mlp64", "final"),
                   ("nokf", "final"), ("d4nokf", "final"), ("mlp64nokf", "final")):
        for f, o in CELLS:
            ka, sa, ta = data[(a_, f, o)]; kb, sb, tb = data[(b_, f, o)]
            assert ka == kb
            seeds = np.array([k[3] for k in ka])
            bs = boot(sa, sb, seeds, rng) * 100; bt = boot(ta, tb, seeds, rng, 2000)
            lines.append(f"{a_} - {b_} {f}/{o}m: {100 * (sa - sb).mean():+.2f} pp [{np.percentile(bs, 2.5):+.2f},{np.percentile(bs, 97.5):+.2f}] "
                         f"dt {(ta - tb).mean():+.2f} s [{np.percentile(bt, 2.5):+.2f},{np.percentile(bt, 97.5):+.2f}]")
        lines.append("")
    text = "\n".join(lines)
    (HERE / "runs/ablation-arch/summary-depth-nokf.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
