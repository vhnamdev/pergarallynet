"""Servo-car test: PergaRallyNet vs every baseline on the same car, and vs the differential-drive results.

Paired over episodes; bootstrap resamples episode seeds (clusters) and initializations. Holm is applied
over factor x offset cells for each comparison. Timeouts count as 75 s. Same initializations on both vehicles.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .analyze_final import FACTORS, OFFSETS, boot, holm, matrix


NETS = ("lstm", "kalmannet")
BASELINES = ("velocity_2", "pn", "imm", "kf_cv", *NETS)


def compare(a, b, seeds, rng, n):
    d = boot(a, b, seeds, rng, n)
    return float((a.mean(1) - b[:, 0]).mean()), [float(np.percentile(d, q)) for q in (2.5, 97.5)], float((np.sum(d <= 0) + 1) / (n + 1))


def main():
    here = Path(__file__).parent / "runs"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--diff", type=Path, default=here / "final-10init/test")
    ap.add_argument("--inits", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--draws", type=int, default=4000)
    a = ap.parse_args()
    rng = np.random.default_rng(0); table, res, sig = {}, {}, {}
    for f in FACTORS:
        for o in OFFSETS:
            if not (a.dir / f"{f}-kf_cv-{o}m.csv").exists():
                continue
            cell = f"{f}/{o}m"
            keys, s, t = matrix(a.dir, f, o, "final", a.inits); seeds = np.array([k[3] for k in keys]); known = set(keys)
            row = {"final": (100 * s.mean(), t.mean(), *(100 * s.mean(0)).tolist())}
            for b in ("velocity_2", "pn", "imm", "kf_cv", "lstm", "kalmannet", "oracle", "diff_final", "diff_kf_cv"):
                try:
                    kb, sb, tb = (matrix(a.diff, f, o, b[5:], a.inits if b == "diff_final" else None) if b.startswith("diff")
                                  else matrix(a.dir, f, o, b, a.inits if b in NETS else None))
                except FileNotFoundError:
                    continue
                pick = [i for i, k in enumerate(kb) if k in known]
                assert [kb[i] for i in pick] == keys
                sb, tb = sb[pick].mean(1, keepdims=True), tb[pick].mean(1, keepdims=True)
                row[b] = (100 * sb.mean(), tb.mean())
                if b not in ("oracle", "diff_kf_cv"):
                    d, ci, p = compare(s, sb, seeds, rng, a.draws); dt, cit, _ = compare(t, tb, seeds, rng, a.draws // 2)
                    res[f"{b}:{cell}"] = {"diff_pp": 100 * d, "ci_pp": [100 * c for c in ci], "p_superior": p, "diff_s": dt, "ci_s": cit}
            table[cell] = row
    for b in (*BASELINES, "diff_final"):
        cells = [k for k in res if k.startswith(b + ":")]
        if not cells:
            continue
        for k, p in zip(cells, holm(np.array([res[k]["p_superior"] for k in cells]))):
            res[k]["p_holm"] = float(p)
    labs = ["velocity_2", "pn", "imm", "kf_cv", "lstm", "kalmannet", "final", "oracle", "diff_kf_cv", "diff_final"]
    lines = [f"{len(keys)} episodes per cell, inits {a.inits}", "reunion rate % / mean bounded time s", "cell".ljust(13) + "".join(l.rjust(16) for l in labs)]
    for c, r in table.items():
        lines.append(c.ljust(13) + "".join((f"{r[l][0]:9.2f}/{r[l][1]:5.1f}s" if l in r else "").rjust(16) for l in labs))
    lines.append("\nPergaRallyNet on the servo car minus:")
    for k, v in res.items():
        lines.append(f"{k:26s}{v['diff_pp']:+6.2f} pp [{v['ci_pp'][0]:+.2f},{v['ci_pp'][1]:+.2f}] p_holm={v['p_holm']:.4f}  {v['diff_s']:+.2f} s [{v['ci_s'][0]:+.2f},{v['ci_s'][1]:+.2f}]")
    for b in BASELINES:
        lost = [k for k, v in res.items() if k.startswith(b + ":") and v["diff_pp"] <= 0]
        n = sum(k.startswith(b + ":") for k in res)
        if not n:
            continue
        lines.append(f"wins vs {b}: {n - len(lost)}/{n}; not won: {lost}")
    print("\n".join(lines))
    (a.dir / "summary.txt").write_text("\n".join(lines) + "\n"); (a.dir / "summary.json").write_text(json.dumps({"table": table, "comparisons": res}, indent=1))


if __name__ == "__main__":
    main()
