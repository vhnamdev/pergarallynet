"""PergaRallyNet and plain KF-CV vs the beacon-discarding Kalman baselines (kf_reject.py), both vehicles.

Paired cluster bootstrap over episode seeds and initializations (every seed has the same number of
episodes, so seed means are resampled), 40000 draws, Holm over the 12 cells of each comparison.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .analyze_final import FACTORS, OFFSETS, holm, matrix

LABELS = ("kfrej", "kfrej_r03", "kfdrop")


def by_seed(keys, m):
    s = np.array([k[3] for k in keys]); u = np.unique(s)
    assert len({(s == x).sum() for x in u}) == 1
    return np.stack([m[s == x].mean(0) for x in u])


def boot(a, b, rng, n):
    S, I = a.shape
    d = np.empty(n)
    for k in range(0, n, 2000):
        r = rng.integers(0, S, (2000, S)); c = rng.integers(0, I, (2000, I))
        d[k:k + 2000] = a[r[:, :, None], c[:, None, :]].mean((1, 2)) - b[r, 0].mean(1)
    return d


def main():
    runs = Path(__file__).parent / "runs"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test", type=Path, default=runs / "kf-reject/test")
    ap.add_argument("--runs", type=Path, default=runs)
    ap.add_argument("--draws", type=int, default=40000)
    a = ap.parse_args()
    rng = np.random.default_rng(0); out, lines = {}, []
    for v, ref, inits in (("diff", a.runs / "final-10init/test", list(range(1, 11))),
                          ("car", a.runs / "ackermann-test/L30-S30", [1, 2, 3])):
        lines += [f"== {v}: reunion rate % / mean bounded time s ({len(inits)} inits)",
                  "cell".ljust(13) + "".join(x.rjust(16) for x in ("kf_cv", *LABELS, "final"))]
        res = {}
        for f in FACTORS:
            for o in OFFSETS:
                cell = f"{f}/{o}m"
                keys, s, t = matrix(ref, f, o, "final", inits); data = {"final": (s, t)}
                kk, sk, tk = matrix(ref, f, o, "kf_cv", None); assert kk == keys; data["kf_cv"] = (sk, tk)
                for l in LABELS:
                    kb, sb, tb = matrix(a.test / v, f, o, l, None); assert kb == keys; data[l] = (sb, tb)
                lines.append(cell.ljust(13) + "".join(f"{100 * data[x][0].mean():9.2f}/{data[x][1].mean():5.1f}s" for x in ("kf_cv", *LABELS, "final")))
                m = {x: (by_seed(keys, p), by_seed(keys, q)) for x, (p, q) in data.items()}
                for x, y in [("final", l) for l in LABELS] + [(l, "kf_cv") for l in LABELS]:
                    d = 100 * boot(m[x][0], m[y][0], rng, a.draws); dt = boot(m[x][1], m[y][1], rng, a.draws)
                    diff = 100 * (m[x][0].mean() - m[y][0].mean())
                    tail = d <= 0 if x == "final" else d >= 0        # filters: test that discarding is worse
                    res.setdefault(f"{x} - {y}", {})[cell] = {
                        "diff_pp": diff, "ci_pp": np.percentile(d, [2.5, 97.5]).tolist(), "p": float((tail.sum() + 1) / (len(d) + 1)),
                        "diff_s": float(m[x][1].mean() - m[y][1].mean()), "ci_s": np.percentile(dt, [2.5, 97.5]).tolist()}
        for name, cells in res.items():
            for c, p in zip(cells.values(), holm(np.array([c["p"] for c in cells.values()]))):
                c["p_holm"] = float(p)
            good = (lambda c: c["diff_pp"] > 0) if name.startswith("final") else (lambda c: c["diff_pp"] < 0)
            lines.append(f"-- {v}: {name}   ({'first better' if name.startswith('final') else 'first worse'} {sum(map(good, cells.values()))}/12, "
                         f"significant {sum(good(c) and c['p_holm'] < .05 for c in cells.values())}/12)")
            for k, c in cells.items():
                lines.append(f"{k:13s}{c['diff_pp']:+6.2f} pp [{c['ci_pp'][0]:+.2f},{c['ci_pp'][1]:+.2f}] p_holm={c['p_holm']:.4f}  "
                             f"{c['diff_s']:+.2f} s [{c['ci_s'][0]:+.2f},{c['ci_s'][1]:+.2f}]")
        out[v] = res; lines.append("")
    print("\n".join(lines))
    (a.test.parent / "summary.txt").write_text("\n".join(lines)); (a.test.parent / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
