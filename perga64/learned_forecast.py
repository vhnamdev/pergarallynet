"""Learned group-motion forecaster (P2): a small network replaces the Kalman intercept forecast.

Input: up to six cached footprints relative to the latest one (age, dx, dy, present), rotated so
that the latest displacement points along +x (rotation-normalized; the output is rotated back).
Output: displacement of the true group position from the latest mark at horizons 0, 2, ..., 24 s.
Supervision uses true group positions from training-seed simulations, with the same mismatch
factors (noise, bursts, delay, outliers, Gilbert-Elliott loss) the controller faces.
"""

import argparse
import json
from math import atan2, cos, sin
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from torch import nn

from . import baselines, coverage_scenarios as extra
from . import evaluate_intercept as intercept
from .footprint import CACHE_SIZE, Footprint
from .realism import FACTORS, RealisticWorld
from .simulation import DT, EPISODE_TICKS
from .splits import SPLITS

HORIZONS_S = np.arange(0, 25, 2.0)
IN = CACHE_SIZE * 4
RESIDUAL_IN = IN + 2 * len(HORIZONS_S)


class Forecaster(nn.Module):
    def __init__(self, width: int = 96, residual: bool = False):
        super().__init__()
        self.residual = residual
        self.net = nn.Sequential(nn.Linear(RESIDUAL_IN if residual else IN, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2 * len(HORIZONS_S)))

    def forward(self, x):
        out = self.net(x).view(-1, len(HORIZONS_S), 2)
        if self.residual:  # correction on top of the Kalman forecast carried in the input
            out = out + x[:, IN:].view(-1, len(HORIZONS_S), 2)
        return out


def encode(marks) -> tuple[np.ndarray, float, tuple[float, float], int]:
    """Return features, rotation angle, latest position and latest tick."""
    marks = list(marks)[-CACHE_SIZE:]
    last = marks[-1]
    if len(marks) >= 2:
        ang = atan2(last.y_m - marks[-2].y_m, last.x_m - marks[-2].x_m)
    else:
        ang = 0.0
    c, s = cos(-ang), sin(-ang)
    feats = np.zeros((CACHE_SIZE, 4), dtype=np.float32)
    for i, m in enumerate(reversed(marks)):
        dx, dy = m.x_m - last.x_m, m.y_m - last.y_m
        feats[i] = ((last.tick - m.tick) * DT / 30.0, (c * dx - s * dy) / 10.0, (s * dx + c * dy) / 10.0, 1.0)
    return feats.reshape(-1), ang, (last.x_m, last.y_m), last.tick


def kf_block(kf, ang, lx, ly, lt) -> np.ndarray:
    """Kalman forecast at the horizons, in the same rotated, latest-mark-relative frame (/10 m)."""
    pred = kf.predictor(); c, s = cos(-ang), sin(-ang); out = []
    for h in HORIZONS_S:
        x, y = pred(lt + int(round(h / DT)))
        dx, dy = x - lx, y - ly
        out.append(((c * dx - s * dy) / 10.0, (s * dx + c * dy) / 10.0))
    return np.asarray(out, np.float32).reshape(-1)


def snapshots(rows, factors, rng: Random, residual: bool = False):
    X, Y = [], []
    for row in rows:
        factor = factors[rng.randrange(len(factors))]
        scn = baselines.scenario(row, 3)
        w = RealisticWorld(scn, FACTORS[factor], row["seed"] * 977 + 5)
        last = None
        kf = baselines.make_estimator("kf_cv"); kf_seen = -1
        for tick in range(EPISODE_TICKS):
            w.tick = tick
            w.true_pose = w.true_pose.__class__(1e6, 1e6, 0.0)  # keep the rover far away: never 'done'
            w.observe()
            if not w.cache:
                continue
            key = tuple(m.tick for m in w.cache)
            if key == last:
                continue
            last = key
            if w.cache[-1].tick != kf_seen:
                kf_seen = w.cache[-1].tick; kf.update(w.cache[-1])
            f, ang, (lx, ly), lt = encode(w.cache)
            if residual:
                f = np.concatenate([f, kf_block(kf, ang, lx, ly, lt)])
            c, s = cos(-ang), sin(-ang)
            ys = []
            for h in HORIZONS_S:
                t = min(EPISODE_TICKS + 300, lt + int(round(h / DT)))
                gx, gy = w.odometry_position(*scn.group_position(t))
                dx, dy = gx - lx, gy - ly
                ys.append(((c * dx - s * dy) / 10.0, (s * dx + c * dy) / 10.0))
            X.append(f); Y.append(ys)
    return np.asarray(X, np.float32), np.asarray(Y, np.float32)


class LearnedPredictor:
    """Drop-in estimator with the baselines.make_estimator interface (update / predictor)."""

    def __init__(self, model: Forecaster):
        self.model = model
        self.marks: list[Footprint] = []
        self.kf = baselines.make_estimator("kf_cv") if model.residual else None

    def update(self, mark: Footprint):
        if self.kf is not None:
            self.kf.update(mark)
        self.marks.append(mark)
        self.marks = sorted(self.marks, key=lambda m: m.tick)[-CACHE_SIZE:]

    def update_cache(self, cache):
        self.marks = list(cache)[-CACHE_SIZE:]

    def predictor(self):
        f, ang, (lx, ly), lt = encode(self.marks)
        if self.kf is not None:
            f = np.concatenate([f, kf_block(self.kf, ang, lx, ly, lt)]).astype(np.float32)
        with torch.inference_mode():
            out = self.model(torch.from_numpy(f)[None])[0].numpy() * 10.0
        c, s = cos(ang), sin(ang)
        pts = np.stack([lx + c * out[:, 0] - s * out[:, 1], ly + s * out[:, 0] + c * out[:, 1]], axis=1)

        def predict(tick):
            h = max(0.0, min(HORIZONS_S[-1], (tick - lt) * DT))
            return float(np.interp(h, HORIZONS_S, pts[:, 0])), float(np.interp(h, HORIZONS_S, pts[:, 1]))
        return predict


_MODEL: Forecaster | None = None


def load(path: Path) -> Forecaster:
    global _MODEL
    state = torch.load(path, weights_only=True)
    m = Forecaster(residual=state["net.0.weight"].shape[1] == RESIDUAL_IN); m.load_state_dict(state); m.eval(); _MODEL = m
    torch.set_num_threads(1)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--factors", nargs="+", default=["ideal", "delay", "outliers", "ge_loss"])
    ap.add_argument("--residual", action="store_true", help="learn a correction to the KF-CV forecast")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); rng = Random(a.seed); t0 = perf_counter()
    paths = [c.name for c in extra.PATHS if c.name != "fast_straight"]
    train_rows = baselines.manifest(paths, extra.DELIVERY, extra.NOISES, list(SPLITS["train"])[:48])
    val_rows = baselines.manifest(paths, extra.DELIVERY, extra.NOISES, list(SPLITS["val"])[:8])
    Xt, Yt = snapshots(train_rows, a.factors, rng, a.residual)
    Xv, Yv = snapshots(val_rows, a.factors, Random(a.seed + 1), a.residual)
    print("snapshots", len(Xt), len(Xv), f"{perf_counter()-t0:.0f}s", flush=True)
    model = Forecaster(residual=a.residual)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    Xt_, Yt_ = torch.from_numpy(Xt), torch.from_numpy(Yt)
    Xv_, Yv_ = torch.from_numpy(Xv), torch.from_numpy(Yv)
    best = (1e9, None)
    for e in range(a.epochs):
        model.train(); perm = torch.randperm(len(Xt_))
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            loss = torch.nn.functional.smooth_l1_loss(model(Xt_[b]), Yt_[b], beta=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            err = (model(Xv_) - Yv_).norm(dim=-1).mean(0) * 10
        if err.mean() < best[0]:
            best = (err.mean().item(), {k: v.clone() for k, v in model.state_dict().items()})
        if e % 10 == 0 or e == a.epochs - 1:
            print(e, "val mean err m", round(err.mean().item(), 3), "at 0/6/12 s",
                  [round(err[i].item(), 3) for i in (0, 3, 6)], flush=True)
    torch.save(best[1], a.out / "forecaster.pt")
    (a.out / "summary.json").write_text(json.dumps({"val_mean_err_m": best[0], "train": len(Xt), "val": len(Xv),
                                                    "factors": a.factors, "seconds": round(perf_counter() - t0, 1)}))


if __name__ == "__main__":
    main()


class GatedPredictor:
    """KF-CV by default; switch to the learned forecaster while the KF looks unreliable.

    Alarm = normalized innovation squared (NIS) of any of the last `window` beacons above `nis`
    (chi-square, 2 dof), or a gap of more than `gap_s` seconds between the last two beacons.
    Thresholds are fixed a priori (99% chi-square; two missed beacons), not tuned on val.
    """

    def __init__(self, model: Forecaster, nis: float = 9.21, gap_s: float = 10.0, window: int = 3):
        self.kf = baselines.make_estimator("kf_cv")
        self.learned = LearnedPredictor(model)
        self.nis_thr, self.gap_ticks, self.window = nis, gap_s / DT, window
        self.recent: list[float] = []
        self.gap = 0
        self.last_tick = None
        self.alarms = 0
        self.updates = 0

    def _nis(self, mark: Footprint) -> float:
        kf = self.kf
        if kf.x is None:
            return 0.0
        dt = (mark.tick - kf.tick) * DT
        F = kf._F(dt)
        x = F @ kf.x
        P = F @ kf.P @ F.T + kf._Q(dt)
        S = P[:2, :2] + kf.r ** 2 * np.eye(2)
        v = np.array([mark.x_m, mark.y_m]) - x[:2]
        return float(v @ np.linalg.solve(S, v))

    def update(self, mark: Footprint):
        self.recent = (self.recent + [self._nis(mark)])[-self.window:]
        self.gap = 0 if self.last_tick is None else mark.tick - self.last_tick
        self.last_tick = mark.tick
        self.kf.update(mark)
        self.learned.update(mark)

    def alarm(self) -> bool:
        return max(self.recent, default=0.0) > self.nis_thr or self.gap > self.gap_ticks

    def predictor(self):
        self.updates += 1
        if self.alarm():
            self.alarms += 1
            return self.learned.predictor()
        return self.kf.predictor()
