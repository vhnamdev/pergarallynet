"""Step 1 of the learning upgrade: retrain the matched policies against a Kalman teacher.

Changes relative to the original pipeline (train_stress + train_dagger):
- teacher: KF-CV intercept + the same pursuit tracker (baselines.kf_cv) instead of constant acceleration
- inputs: the 14 original features (smoothed footprints) plus 6 Kalman features per side:
  estimated current group position and velocity, and the lead (intercept) point, in the rover frame
- data: train seeds only, all 16 expanded paths x 4 delivery regimes x 3 noise levels,
  start offsets cycling 3/6/9 m
- selection-time evaluation reuses evaluate_gate.rollout with the KF intercept (as in evaluate_kf_gate)

Architecture, losses, optimizer, DAgger schedule and selector are unchanged.
"""

import argparse
import csv
import json
from itertools import cycle, islice, product
from pathlib import Path
from random import Random
from time import perf_counter
from unittest.mock import patch

import torch

from . import baselines, coverage_scenarios as extra
from . import evaluate_gate as gate, evaluate_intercept as intercept
from .footprint import Footprint, FootprintWorld, MAX_AGE_TICKS
from .footprint_filter import smooth_footprints
from .model import BilateralPolicy
from .simulation import MAX_WHEEL_SPEED_MPS, WheelCommand, advance_pose
from .splits import SPLITS
from .train_cpu import batches
from .train_footprint import TURN_WEIGHT, losses, score
from .train_dagger import epoch_order
from .train_stress import encode_history as base_features

FEATURE_COUNT = 20
OFFSETS = (3, 6, 9)
BATCH = 16


# ------------------------------------------------------------ per-world Kalman tracker

class Tracker:
    def __init__(self, estimator: str = "kf_cv"):
        self.filter = baselines.make_estimator(estimator)
        self.seen = -1
        self.predict = None

    def refresh(self, world: FootprintWorld):
        if world.cache and world.cache[-1].tick != self.seen:
            self.seen = world.cache[-1].tick
            self.filter.update(world.cache[-1])
            self.predict = self.filter.predictor()
        if not world.cache:
            self.predict = None
        return self.predict


def tracker(world: FootprintWorld) -> Tracker:
    if not hasattr(world, "_kf_tracker"):
        world._kf_tracker = Tracker()
    return world._kf_tracker


def lead(world: FootprintWorld, _prediction=None) -> Footprint:
    return intercept.lead_target(world, tracker(world).refresh(world))


def features(world: FootprintWorld, fresh: bool, *, footprints=None):
    left, right = base_features(world, fresh, footprints=footprints)
    predict = tracker(world).refresh(world)
    if predict is None:
        extra_l = extra_r = (0.0,) * 6
    else:
        now = predict(world.tick)
        soon = predict(world.tick + 10)
        p = world.relative_target(Footprint(world.tick, *now))
        q = world.relative_target(Footprint(world.tick, *soon))
        v_f, v_l = (q.forward_m - p.forward_m), (q.left_m - p.left_m)  # rover-frame displacement per 1 s
        t = world.relative_target(lead(world))
        extra_l = (p.forward_m / 10, p.left_m / 10, v_f / 0.5, v_l / 0.5, t.forward_m / 10, t.left_m / 10)
        extra_r = (p.forward_m / 10, -p.left_m / 10, v_f / 0.5, -v_l / 0.5, t.forward_m / 10, -t.left_m / 10)
    return tuple(left) + extra_l, tuple(right) + extra_r


TEACHER = "kf_cv"


def oracle_lead(world: FootprintWorld) -> Footprint:
    """Privileged intercept from the true group position and velocity (training labels only)."""
    scn, t = world.scenario, world.tick
    g0 = world.odometry_position(*scn.group_position(t))
    g1 = world.odometry_position(*scn.group_position(t + 1))
    vx, vy = (g1[0] - g0[0]) / 0.1, (g1[1] - g0[1]) / 0.1
    predict = lambda tick: (g0[0] + vx * (tick - t) * 0.1, g0[1] + vy * (tick - t) * 0.1)
    rover_x, rover_y = world.odometry_position(world.pose.x_m, world.pose.y_m)
    for k in range(0, intercept.MAX_LEAD_TICKS + 1, intercept.LEAD_STEP_TICKS):
        x, y = predict(t + k)
        if ((x - rover_x) ** 2 + (y - rover_y) ** 2) ** 0.5 <= intercept.CHASE_SPEED_MPS * k * 0.1:
            break
    return Footprint(t, x, y)


def teacher_command(world: FootprintWorld) -> WheelCommand:
    predict = tracker(world).refresh(world)
    if TEACHER == "oracle":
        return baselines.pursuit(world.relative_target(oracle_lead(world)), 0.47)
    if predict is None:
        return WheelCommand(0.0, 0.0)
    return baselines.pursuit(world.relative_target(lead(world)), 0.47)


# ------------------------------------------------------------ data

def plan(split: str, per_cell: int, seed: int) -> list[dict]:
    order = list(SPLITS[split]); Random(seed).shuffle(order)
    seeds, offsets = cycle(order), cycle(OFFSETS)
    return [{"course": c.name, "channel": ch, "noise_std_m": n, "seed": s, "offset": next(offsets)}
            for c, ch, n in product(extra.PATHS, extra.DELIVERY, extra.NOISES)
            for s in islice(seeds, per_cell)]


TRAIN_FACTORS: tuple[str, ...] = ()


def make_world(row: dict) -> FootprintWorld:
    key = {k: row[k] for k in ("course", "channel", "noise_std_m", "seed")}
    scn = baselines.scenario(key, row["offset"])
    if not TRAIN_FACTORS:
        return FootprintWorld(scn)
    from .realism import FACTORS, RealisticWorld
    factor = TRAIN_FACTORS[(row["seed"] * 7 + row["offset"]) % len(TRAIN_FACTORS)]
    return RealisticWorld(scn, FACTORS[factor], row["seed"] * 131 + row["offset"])


@torch.inference_mode()
def collect(rows: list[dict], model: BilateralPolicy | None) -> tuple[list, int]:
    """Roll out the teacher (model=None) or the learner; label every visited state with the teacher."""
    data, wins = [], 0
    for start in range(0, len(rows), 144):
        worlds = [make_world(r) for r in rows[start:start + 144]]
        seen = [()] * len(worlds); smooth = [()] * len(worlds)
        xs = [[] for _ in worlds]; ys = [[] for _ in worlds]
        active = list(range(len(worlds))); state = None
        while active:
            feats, labels = [], []
            for i in active:
                w = worlds[i]; obs = w.observe()
                cache = tuple(w.cache)
                if cache != seen[i]:
                    smooth[i] = smooth_footprints(cache); seen[i] = cache
                f = features(w, obs.fresh, footprints=smooth[i])
                _, label, _ = advance_pose(w.pose, teacher_command(w))
                y = (label.left_mps / MAX_WHEEL_SPEED_MPS, label.right_mps / MAX_WHEEL_SPEED_MPS)
                xs[i].append(f); ys[i].append(y); feats.append([f]); labels.append(y)
            if model is not None:
                out, state = model(torch.tensor(feats, dtype=torch.float32), state)
                cmds = out[:, 0].tolist()
            else:
                cmds = labels
            keep = []
            for slot, i in enumerate(active):
                l, r = cmds[slot]
                worlds[i].step(WheelCommand(l * MAX_WHEEL_SPEED_MPS, r * MAX_WHEEL_SPEED_MPS))
                if not worlds[i].done:
                    keep.append(slot)
            if model is not None and len(keep) < len(active):
                state = state.reshape(1, len(active), 2, -1)[:, keep].flatten(1, 2)
            active = [active[s] for s in keep]
        wins += sum(w.reunited for w in worlds)
        data.extend(zip(xs, ys))
    return data, wins


def tensors(raw):
    return [(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), torch.zeros(len(y), dtype=torch.bool)) for x, y in raw]


def fit(model, opt, data, seed):
    model.train(); tot = n = 0
    for f, t, valid, _ in batches(data, BATCH, epoch_order(data, seed)):
        opt.zero_grad(set_to_none=True)
        pred, _ = model(f)
        wheel, turn = losses(pred[valid], t[valid])
        (wheel + TURN_WEIGHT * turn).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); k = valid.sum().item(); tot += k * wheel.item(); n += k
    return tot / n


# ------------------------------------------------------------ evaluation

def evaluate(models: dict, rows: list[dict], offset: int) -> list[dict]:
    with (patch.object(gate, "world_from_row", lambda row: FootprintWorld(baselines.scenario(row, offset))),
          patch.object(gate, "lead_target", lead),
          patch.object(gate, "encode_history", features)):
        return gate.rollout(models, rows, 144, teacher_margin_m=0.01, stale_close_teacher=True,
                            filter_footprints=True, filter_network_inputs=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--per-cell", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--val-every", type=int, default=2, help="use every n-th validation cell row")
    ap.add_argument("--teacher", choices=("kf_cv", "oracle"), default="kf_cv")
    ap.add_argument("--train-factors", nargs="*", default=[])
    ap.add_argument("--skip-val", action="store_true")
    a = ap.parse_args()
    global TEACHER, TRAIN_FACTORS
    TEACHER = a.teacher
    TRAIN_FACTORS = tuple(a.train_factors)
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(a.threads); torch.use_deterministic_algorithms(True); torch.manual_seed(a.seed)
    t0 = perf_counter(); log = {"seed": a.seed, "feature_count": FEATURE_COUNT, "teacher": TEACHER, "train_factors": list(TRAIN_FACTORS)}

    demos, wins = collect(plan("train", a.per_cell, a.seed), None)
    log["teacher_train"] = {"episodes": len(demos), "reunited": wins}
    print("teacher demos", len(demos), wins, f"{perf_counter()-t0:.0f}s", flush=True)
    data = tensors(demos)
    models = {n: BilateralPolicy(bridge=(n == "bridge"), feature_count=FEATURE_COUNT) for n in ("bridge", "control")}
    models["control"].load_state_dict(models["bridge"].state_dict())
    for name, m in models.items():
        opt = torch.optim.AdamW(m.parameters(), lr=0.002)
        for e in range(a.epochs):
            loss = fit(m, opt, data, a.seed * 100 + e)
        print(name, "bc final loss", round(loss, 5), f"{perf_counter()-t0:.0f}s", flush=True)
    for rnd in (1, 2):
        rows = plan("train", 1, a.seed + 1000 * rnd)
        for name, m in models.items():
            raw, w = collect(rows, m)
            data += tensors(raw)
            print("round", rnd, name, "learner reunited", w, len(raw), flush=True)
        for name, m in models.items():
            opt = torch.optim.AdamW(m.parameters(), lr=0.0005)
            for e in range(2):
                fit(m, opt, data, a.seed * 100 + 50 + 10 * rnd + e)
        print("round", rnd, "done", f"{perf_counter()-t0:.0f}s", flush=True)
    for name, m in models.items():
        m.eval()
        torch.save({"bridge": m.bridge, "feature_count": FEATURE_COUNT, "teacher": TEACHER, "model_state": m.state_dict()},
                   a.out / f"{name}.pt")
    if a.skip_val:
        log["seconds"] = round(perf_counter() - t0, 1)
        (a.out / "summary.json").write_text(json.dumps(log, indent=2)); return
    # validation with the selector (validation seeds only)
    val = baselines.manifest([c.name for c in extra.PATHS], extra.DELIVERY, extra.NOISES, list(SPLITS["val"]))[::a.val_every]
    log["validation"] = {}
    for off in (3, 9):
        res = evaluate(models, val, off)
        base = [baselines.rollout(baselines.scenario(r, off), "kf_cv") for r in val]
        with (a.out / f"val-{off}m.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
        feas = [i for i, r in enumerate(val) if r["course"] != "fast_straight"]
        hyb = sum(res[i]["reunited"] for i in feas); kf = sum(base[i]["reunited"] for i in feas)
        cap = lambda d: d["seconds"] if d["reunited"] else 75.0
        dt = sum(cap(res[i]) - cap(base[i]) for i in feas) / len(feas)
        log["validation"][off] = {"n": len(feas), "hybrid": hyb, "kf_cv": kf, "mean_dt_s": round(dt, 3),
                                  "teacher_share": sum(r["teacher_steps"] for r in res) / sum(r["steps"] for r in res)}
        print("val", off, log["validation"][off], flush=True)
    log["seconds"] = round(perf_counter() - t0, 1)
    (a.out / "summary.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
