"""Neural-network baselines for the locked test (reviewer request: compare with other networks).

Two baselines, both trained only on train seeds with the same mismatch factors as PergaRallyNet
(ideal, delay, outliers, ge_loss):

lstm       End-to-end recurrent policy. A conventional 2-layer LSTM (hidden 64) maps the same 20
           per-step features (left-side view: smoothed footprints + Kalman state) straight to the two
           wheel speeds. No selector, no geometric fallback, no mirrored branches. Same KF-CV pursuit
           teacher, same data plan, losses, optimizer and DAgger schedule as train_kf.py.
kalmannet  KalmanNet (Revach et al., IEEE TSP 2022) on the constant-velocity model: the Kalman gain
           is produced by a GRU from the observation difference, innovation, and the forward
           evolution / update differences. Trained supervised on true group positions (0-10 s
           ahead). Driven by the same intercept search and pure-pursuit tracker as KF-CV.

Usage (from the repository root):
  python3 -m perga64.nn_baselines train-lstm --seed 1 --out perga64/runs/nn-baselines/lstm-seed-1
  python3 -m perga64.nn_baselines train-kalmannet --seed 1 --out perga64/runs/nn-baselines/kalmannet-seed-1
  python3 -m perga64.nn_baselines test --root perga64/runs/nn-baselines --inits 1 2 3
"""

import argparse
import csv
import json
from math import hypot
from multiprocessing import Pool
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from torch import nn

from . import baselines, coverage_scenarios as extra
from . import evaluate_intercept as intercept
from . import train_kf
from .footprint import Footprint
from .footprint_filter import smooth_footprints
from .realism import FACTORS, RealisticWorld
from .simulation import DT, EPISODE_TICKS, MAX_WHEEL_SPEED_MPS, WheelCommand
from .splits import SPLITS

TRAIN_FACTORS = ("ideal", "delay", "outliers", "ge_loss")
TEST_SEEDS = range(6000, 6030)
FEASIBLE = [c.name for c in extra.PATHS if c.name != "fast_straight"]


# ============================================================ 1. end-to-end LSTM policy

class LSTMPolicy(nn.Module):
    """Same call interface as model.BilateralPolicy: [B, T, 2, F] -> ([B, T, 2], state).

    Only the left-side features are used (the right side is their mirror). The LSTM state (h, c)
    is packed into one tensor shaped [1, B * 2, ...] so that train_kf.collect can slice it."""

    HIDDEN, LAYERS = 64, 2

    def __init__(self, *, bridge: bool = False, feature_count: int = train_kf.FEATURE_COUNT):
        super().__init__()
        self.bridge = bridge
        self.lstm = nn.LSTM(feature_count, self.HIDDEN, num_layers=self.LAYERS, batch_first=True)
        self.head = nn.Linear(self.HIDDEN, 2)

    def _unpack(self, state, batch):
        if state is None:
            return None
        s = state.reshape(batch, 2, self.LAYERS, self.HIDDEN).permute(1, 2, 0, 3)  # [h/c, L, B, H]
        return s[0].contiguous(), s[1].contiguous()

    def forward(self, features, state=None):
        batch = features.shape[0]
        out, (h, c) = self.lstm(features[:, :, 0], self._unpack(state, batch))
        packed = torch.stack((h, c)).permute(2, 0, 1, 3).reshape(1, batch * 2, self.LAYERS * self.HIDDEN)
        return torch.tanh(self.head(out)), packed


def train_lstm(out: Path, seed: int, per_cell: int = 2, epochs: int = 10):
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    train_kf.TRAIN_FACTORS = TRAIN_FACTORS
    t0 = perf_counter()
    demos, wins = train_kf.collect(train_kf.plan("train", per_cell, seed), None)
    data = train_kf.tensors(demos)
    m = LSTMPolicy()
    opt = torch.optim.AdamW(m.parameters(), lr=0.002)
    for e in range(epochs):
        loss = train_kf.fit(m, opt, data, seed * 100 + e)
    print("lstm bc loss", round(loss, 5), f"{perf_counter()-t0:.0f}s", flush=True)
    log = {"seed": seed, "params": sum(p.numel() for p in m.parameters()), "teacher_reunited": wins,
           "bc_loss": loss, "dagger": []}
    for rnd in (1, 2):
        raw, w = train_kf.collect(train_kf.plan("train", 1, seed + 1000 * rnd), m)
        data += train_kf.tensors(raw)
        opt = torch.optim.AdamW(m.parameters(), lr=0.0005)
        for e in range(2):
            loss = train_kf.fit(m, opt, data, seed * 100 + 50 + 10 * rnd + e)
        log["dagger"].append({"round": rnd, "learner_reunited": w, "episodes": len(raw), "loss": loss})
        print("round", rnd, "learner reunited", w, len(raw), f"{perf_counter()-t0:.0f}s", flush=True)
    m.eval()
    torch.save(m.state_dict(), out / "lstm.pt")
    log["seconds"] = round(perf_counter() - t0, 1)
    (out / "summary.json").write_text(json.dumps(log, indent=2))


@torch.inference_mode()
def rollout_policy(model, rows, offset, factor):
    """Network commands are executed directly (no selector, no fallback)."""
    from .evaluate_realism import world as make_world
    res = []
    for start in range(0, len(rows), 144):
        chunk = rows[start:start + 144]
        worlds = [make_world(r, offset, factor) for r in chunk]
        seen = [()] * len(worlds); smooth = [()] * len(worlds)
        closest = [w.distance_m for w in worlds]
        active = list(range(len(worlds))); state = None
        while active:
            feats = []
            for i in active:
                w = worlds[i]; obs = w.observe(); cache = tuple(w.cache)
                if cache != seen[i]:
                    smooth[i] = smooth_footprints(cache); seen[i] = cache
                feats.append([train_kf.features(w, obs.fresh, footprints=smooth[i])])
            outp, state = model(torch.tensor(feats, dtype=torch.float32), state)
            cmds = outp[:, 0].tolist(); keep = []
            for slot, i in enumerate(active):
                l, r = cmds[slot]
                worlds[i].step(WheelCommand(l * MAX_WHEEL_SPEED_MPS, r * MAX_WHEEL_SPEED_MPS))
                closest[i] = min(closest[i], worlds[i].distance_m)
                if not worlds[i].done:
                    keep.append(slot)
            if len(keep) < len(active):
                state = state.reshape(1, len(active), 2, -1)[:, keep].flatten(1, 2)
            active = [active[s] for s in keep]
        for r, w, c in zip(chunk, worlds, closest):
            res.append({**r, "offset_m": offset, "factor": factor, "reunited": w.reunited,
                        "seconds": round(w.tick * DT, 1), "closest_m": round(c, 4)})
    return res


# ============================================================ 2. KalmanNet

HORIZONS_S = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)


class KalmanNetCore(nn.Module):
    """Learned Kalman gain for x = [px, py, vx, vy] with H = [I 0] and F(dt) known."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(13, hidden), nn.ReLU())
        self.gru = nn.GRUCell(hidden, hidden)
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 8))
        self.hidden = hidden
        # Start from a nominal steady-state CV gain (position 0.6, velocity 0.1 1/s) so early
        # training does not diverge; the GRU then learns the gain freely.
        with torch.no_grad():
            self.out[-1].weight.mul_(0.01)
            self.out[-1].bias.copy_(torch.tensor([0.6, 0, 0, 0.6, 0.1, 0, 0, 0.1]))

    @staticmethod
    def F(dt):  # dt: [B]
        B = dt.shape[0]
        F = torch.eye(4).repeat(B, 1, 1)
        F[:, 0, 2] = dt; F[:, 1, 3] = dt
        return F

    def step(self, x_post, x_post_prev, x_prior_prev, z, z_prev, dt, h):
        """One KalmanNet update. All [B, .]. Returns new posterior, prior, hidden."""
        x_prior = torch.bmm(self.F(dt), x_post[:, :, None])[:, :, 0]
        innov = z - x_prior[:, :2]
        f = torch.cat([(z - z_prev) / 2.0, innov / 2.0, (x_post - x_post_prev) / 2.0,
                       (x_post - x_prior_prev) / 2.0, dt[:, None] / 10.0], dim=1)
        h = self.gru(self.inp(f), h)
        K = self.out(h).view(-1, 4, 2)
        x_new = x_prior + torch.bmm(K, innov[:, :, None])[:, :, 0]
        return x_new, x_prior, h


class KalmanNetEstimator:
    """Drop-in estimator with the baselines.make_estimator interface (update / predictor)."""

    def __init__(self, core: KalmanNetCore):
        self.core = core
        self.x = None

    @torch.inference_mode()
    def update(self, mark: Footprint):
        z = torch.tensor([[mark.x_m, mark.y_m]], dtype=torch.float32)
        if self.x is None:
            self.x = torch.tensor([[mark.x_m, mark.y_m, 0.0, 0.0]])
            self.x_prev = self.x.clone(); self.x_prior_prev = self.x.clone(); self.z_prev = z
            self.h = torch.zeros(1, self.core.hidden); self.tick = mark.tick
            return
        dt = torch.tensor([(mark.tick - self.tick) * DT], dtype=torch.float32)
        x_new, x_prior, self.h = self.core.step(self.x, self.x_prev, self.x_prior_prev, z, self.z_prev, dt, self.h)
        self.x_prev, self.x_prior_prev, self.x, self.z_prev = self.x, x_prior, x_new, z
        self.tick = mark.tick

    def predictor(self):
        x, t0 = self.x[0].tolist(), self.tick

        def predict(tick):
            h = max(0, min(intercept.MAX_FORECAST_TICKS, tick - t0)) * DT
            return x[0] + x[2] * h, x[1] + x[3] * h
        return predict


def sequences(rows, factors, rng: Random):
    """Per episode: list of (tick, x, y) for each new latest mark, and truth at HORIZONS_S."""
    out = []
    for row in rows:
        factor = factors[rng.randrange(len(factors))]
        scn = baselines.scenario(row, 3)
        w = RealisticWorld(scn, FACTORS[factor], row["seed"] * 977 + 5)
        seen = -1; seq = []
        for tick in range(EPISODE_TICKS):
            w.tick = tick
            w.true_pose = w.true_pose.__class__(1e6, 1e6, 0.0)  # rover far away: never 'done'
            w.observe()
            if not w.cache or w.cache[-1].tick == seen:
                continue
            m = w.cache[-1]; seen = m.tick
            truth = [w.odometry_position(*scn.group_position(m.tick + int(round(h / DT)))) for h in HORIZONS_S]
            seq.append(((m.tick, m.x_m, m.y_m), truth))
        if len(seq) >= 2:
            out.append(seq)
    return out


def to_tensors(seqs):
    T = max(len(s) for s in seqs); B = len(seqs)
    z = torch.zeros(B, T, 2); tick = torch.zeros(B, T); y = torch.zeros(B, T, len(HORIZONS_S), 2)
    mask = torch.zeros(B, T, dtype=torch.bool)
    for b, s in enumerate(seqs):
        for t, ((k, mx, my), truth) in enumerate(s):
            z[b, t] = torch.tensor([mx, my]); tick[b, t] = k; y[b, t] = torch.tensor(truth); mask[b, t] = True
    return z, tick, y, mask


def kn_loss(core, z, tick, y, mask):
    B, T, _ = z.shape
    hs = torch.tensor(HORIZONS_S)
    x = torch.cat([z[:, 0], torch.zeros(B, 2)], 1)
    x_prev = x.clone(); x_prior_prev = x.clone(); h = torch.zeros(B, core.hidden)
    losses, counts = [], []
    for t in range(1, T):
        m = mask[:, t]
        dt = torch.where(m, (tick[:, t] - tick[:, t - 1]) * DT, torch.ones(B))
        x_new, x_prior, h_new = core.step(x, x_prev, x_prior_prev, z[:, t], z[:, t - 1], dt, h)
        keep = m[:, None]
        x_prev = torch.where(keep, x, x_prev); x_prior_prev = torch.where(keep, x_prior, x_prior_prev)
        x = torch.where(keep, x_new, x); h = torch.where(keep, h_new, h)
        pred = x[:, None, :2] + hs[None, :, None] * x[:, None, 2:]
        err = torch.nn.functional.smooth_l1_loss(pred, y[:, t], beta=0.1, reduction="none").sum(-1).mean(-1)
        losses.append((err * m).sum()); counts.append(m.sum())
    return torch.stack(losses).sum() / torch.stack(counts).sum()


def train_kalmannet(out: Path, seed: int, epochs: int = 40):
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed); rng = Random(seed); t0 = perf_counter()
    train_rows = baselines.manifest(FEASIBLE, extra.DELIVERY, extra.NOISES, list(SPLITS["train"])[:48])
    val_rows = baselines.manifest(FEASIBLE, extra.DELIVERY, extra.NOISES, list(SPLITS["val"])[:8])
    tr = sequences(train_rows, TRAIN_FACTORS, rng); va = sequences(val_rows, TRAIN_FACTORS, Random(seed + 1))
    print("sequences", len(tr), len(va), f"{perf_counter()-t0:.0f}s", flush=True)
    Vz = to_tensors(va)
    core = KalmanNetCore()
    opt = torch.optim.AdamW(core.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best = (1e9, None); order = list(range(len(tr)))
    for e in range(epochs):
        core.train(); rng.shuffle(order)
        for i in range(0, len(order), 128):
            batch = to_tensors([tr[j] for j in order[i:i + 128]])
            loss = kn_loss(core, *batch)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0); opt.step()
        sched.step(); core.eval()
        with torch.no_grad():
            v = kn_loss(core, *Vz).item()
        if v < best[0]:
            best = (v, {k: t.clone() for k, t in core.state_dict().items()})
        print(e, "val loss", round(v, 4), f"{perf_counter()-t0:.0f}s", flush=True)
    torch.save(best[1], out / "kalmannet.pt")
    # reference: KF-CV forecast error on the same validation sequences (same loss definition)
    (out / "summary.json").write_text(json.dumps({"seed": seed, "val_loss": best[0], "train": len(tr), "val": len(va),
                                                  "params": sum(p.numel() for p in core.parameters()),
                                                  "seconds": round(perf_counter() - t0, 1)}, indent=2))


# ============================================================ locked-test evaluation

_KN: KalmanNetCore | None = None


def _kn_job(args):
    row, offset, factor = args
    from .evaluate_realism import world as make_world
    w = make_world(row, offset, factor)
    orig = baselines.make_estimator
    baselines.make_estimator = lambda name, params=None: KalmanNetEstimator(_KN) if name == "kalmannet" else orig(name, params)
    try:
        r = baselines.rollout(w.scenario, "kalmannet", {}, world=w)
    finally:
        baselines.make_estimator = orig
    return {**row, "offset_m": offset, "factor": factor, **r}


def _kn_init(path):
    global _KN
    torch.set_num_threads(1)
    _KN = KalmanNetCore(); _KN.load_state_dict(torch.load(path, weights_only=True)); _KN.eval()


def _lstm_cell(args):
    path, factor, off, out = args
    torch.set_num_threads(1)
    m = LSTMPolicy(); m.load_state_dict(torch.load(path, weights_only=True)); m.eval()
    rows = baselines.manifest(FEASIBLE, extra.DELIVERY, extra.NOISES, list(TEST_SEEDS))
    t0 = perf_counter()
    res = rollout_policy(m, rows, off, factor)
    write(out, res)
    return f"{out.name} {sum(r['reunited'] for r in res)}/{len(res)} {perf_counter()-t0:.0f}s"


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def test(root: Path, inits, which, workers):
    out = root / "test"; out.mkdir(parents=True, exist_ok=True)
    factors = ["ideal", "delay", "outliers", "ge_loss", "drift_50", "all"]
    rows = baselines.manifest(FEASIBLE, extra.DELIVERY, extra.NOISES, list(TEST_SEEDS))
    if "lstm" in which:
        jobs = [(root / f"lstm-seed-{i}" / "lstm.pt", f, o, out / f"{f}-lstm_{i}-{o}m.csv")
                for i in inits for f in factors for o in (3, 9)]
        jobs = [j for j in jobs if not j[3].exists()]
        with Pool(workers) as pool:
            for msg in pool.imap_unordered(_lstm_cell, jobs):
                print("lstm", msg, flush=True)
    if "kalmannet" in which:
        for i in inits:
            with Pool(workers, initializer=_kn_init, initargs=(root / f"kalmannet-seed-{i}" / "kalmannet.pt",)) as pool:
                for f in factors:
                    for o in (3, 9):
                        path = out / f"{f}-kalmannet_{i}-{o}m.csv"
                        if path.exists():
                            continue
                        t0 = perf_counter()
                        res = pool.map(_kn_job, [(r, o, f) for r in rows], chunksize=16)
                        for r in res:
                            r["policy"] = f"kalmannet_{i}"
                        write(path, res)
                        print("kalmannet", path.name, f"{sum(r['reunited'] for r in res)}/{len(res)}",
                              f"{perf_counter()-t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("train-lstm", "train-kalmannet"):
        p = sub.add_parser(name); p.add_argument("--seed", type=int, required=True); p.add_argument("--out", type=Path, required=True)
        p.add_argument("--threads", type=int, default=1)
    t = sub.add_parser("test"); t.add_argument("--root", type=Path, required=True)
    t.add_argument("--inits", type=int, nargs="+", default=[1, 2, 3])
    t.add_argument("--which", nargs="+", default=["lstm", "kalmannet"]); t.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.mode == "test":
        test(a.root, a.inits, a.which, a.workers); return
    torch.set_num_threads(a.threads)
    (train_lstm if a.mode == "train-lstm" else train_kalmannet)(a.out, a.seed)


if __name__ == "__main__":
    main()
