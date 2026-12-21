"""Paired bootstrap for the MuJoCo test (runs/mujoco-test): PergaRallyNet (inits 1-3) vs baselines."""

import json
from pathlib import Path

import numpy as np

from .analyze_final import boot, holm, matrix

D = Path(__file__).parent / "runs/mujoco-test"
FACTORS = ["ideal", "delay", "outliers", "ge_loss", "all"]
INITS = [1, 2, 3]


def main():
    rng = np.random.default_rng(0)
    table, res = {}, {}
    for f in FACTORS:
        for o in (3, 9):
            cell = f"{f}/{o}m"
            table[cell] = {}
            for lab in ("kf_cv", "imm", "oracle"):
                _, s, t = matrix(D, f, o, lab, None); table[cell][lab] = (100 * s.mean(), t.mean())
            for lab in ("final", "rkf"):
                _, s, t = matrix(D, f, o, lab, INITS); table[cell][lab] = (100 * s.mean(), t.mean())
            for m, b in (("final", "kf_cv"), ("final", "imm"), ("rkf", "kf_cv"), ("final", "rkf")):
                ka, sa, ta = matrix(D, f, o, m, INITS)
                if b in ("final", "rkf"):
                    kb, sb, tb = matrix(D, f, o, b, INITS); sb, tb = sb.mean(1, keepdims=True), tb.mean(1, keepdims=True)
                else:
                    kb, sb, tb = matrix(D, f, o, b, None)
                assert ka == kb
                seeds = np.array([k[3] for k in ka])
                bs = boot(sa, sb, seeds, rng, 4000) * 100; bt = boot(ta, tb, seeds, rng, 2000)
                res[(m, b, cell)] = {"diff_pp": float((sa.mean(1) - sb[:, 0]).mean() * 100),
                                     "ci_pp": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                     "p": float((np.sum(bs <= 0) + 1) / (len(bs) + 1)),
                                     "diff_s": float((ta.mean(1) - tb[:, 0]).mean()),
                                     "ci_s": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]}
    for m, b in (("final", "kf_cv"), ("final", "imm"), ("rkf", "kf_cv"), ("final", "rkf")):
        cells = [k for k in res if k[:2] == (m, b)]
        for k, p in zip(cells, holm(np.array([res[k]["p"] for k in cells]))):
            res[k]["p_holm"] = float(p)
    (D / "summary.json").write_text(json.dumps({"table": table, "comparisons": {f"{m}_vs_{b}:{c}": v for (m, b, c), v in res.items()}}, indent=1))
    print("cell".ljust(12) + "".join(l.rjust(16) for l in ("kf_cv", "imm", "rkf", "final", "oracle")))
    for c, r in table.items():
        print(c.ljust(12) + "".join(f"{r[l][0]:8.2f} {r[l][1]:5.1f}s".rjust(16) for l in ("kf_cv", "imm", "rkf", "final", "oracle")))
    for (m, b, c), v in res.items():
        print(f"{m} vs {b} {c}: {v['diff_pp']:+.2f} [{v['ci_pp'][0]:+.2f},{v['ci_pp'][1]:+.2f}] p_holm={v['p_holm']:.3f} "
              f"dt={v['diff_s']:+.2f} [{v['ci_s'][0]:+.2f},{v['ci_s'][1]:+.2f}]")


if __name__ == "__main__":
    main()
