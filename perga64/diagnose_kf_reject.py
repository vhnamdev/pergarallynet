"""What does the 9.21 gate throw away? Validation beacons only, rover kept far away (open loop)."""
import sys
from collections import Counter

from . import coverage_scenarios as extra
from .baselines import scenario
from .evaluate_realism import rows_for, world
from .kf_reject import make_estimator
from .simulation import EPISODE_TICKS

for policy in sys.argv[1:]:
    for factor in ("ideal", "outliers"):
        n = Counter()
        for row in rows_for(list(range(1000, 1024)))[::7]:
            if row["noise_std_m"] == 0 and factor == "outliers":
                continue                                    # scaling a zero error changes nothing
            w = world(row, 3, factor); est = make_estimator(policy); seen = -1
            kind = {s: f > 1 for a in w.arrivals.values() for s, f in a}
            for w.tick in range(EPISODE_TICKS):
                w.true_pose = w.true_pose.__class__(1e6, 1e6, 0.0); w.observe()
                if not w.cache or w.cache[-1].tick == seen:
                    continue
                seen = w.cache[-1].tick; k = est.rejections; est.update(w.cache[-1])
                o = "outlier" if kind[seen] else "good"
                n[o] += 1; n[o + "_rejected"] += est.rejections - k
            n["episodes"] += 1; n["restarts"] += est.restarts
        r = n["good_rejected"] + n["outlier_rejected"]
        print(policy, factor, dict(n), f"rejected: {r}, of which good beacons {100 * n['good_rejected'] / max(r, 1):.0f}%; "
              f"outliers caught {100 * n['outlier_rejected'] / max(n['outlier'], 1):.0f}%")
