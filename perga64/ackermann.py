"""Front-steer (Ackermann, servo) rover for the reunion task. Network weights are unchanged.

The policies still output two normalized wheel speeds, read here as a request (v, omega). The onboard
computer turns every candidate into a motion the car can make, and sends (v, omega) to the low-level
controller, which sets delta = atan(L * omega / v), limits it, and holds the speed.

What changes relative to the differential-drive code:
1. vehicle: kinematic bicycle (rear-axle reference) with a steering limit and a servo rate limit;
2. geometric command: shortest forward / reverse / reverse-then-forward path to the intercept point,
   replacing the turn in place (used by every baseline and by the selector's geometric candidate);
3. selector: candidates are scored on the motion the car would really make over the look-ahead.

`--vehicle diff` runs the original functions through the same loop and must reproduce the old CSVs.
"""

import argparse
import csv
from dataclasses import dataclass, replace
from math import atan, cos, hypot, pi, radians, sin, tan
from multiprocessing import get_context
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import baselines, evaluate_gate as gate, evaluate_intercept as intercept, train_kf
from .evaluate_realism import rows_for, world as diff_world
from .footprint import ARRIVAL_RADIUS_M, BEACON_TICKS, reference
from .footprint_filter import smooth_footprints
from .realism import FACTORS, RealisticWorld
from .simulation import DT, MAX_WHEEL_SPEED_MPS, REUNION_RADIUS_M, WHEELBASE_M as TRACK_M, Pose, WheelCommand, wrap_angle

CRUISE_MPS = 0.47           # same forward cap as the differential-drive geometric tracker
LOOKAHEAD_STEPS = round(gate.LOOKAHEAD_SECONDS / DT)


@dataclass(frozen=True)
class Car:
    wheelbase_m: float = 0.30
    max_steer_deg: float = 30.0
    servo_deg_s: float = 200.0
    reverse_mps: float = 0.30
    gear_change_m: float = 0.15     # path-length penalty per change of direction
    projection: str = "turn"        # "clip": keep v, limit curvature; "turn": raise |v| to keep omega
    score: str = "path"             # "point": original distance + heading score; "path": path length left

    @property
    def max_steer(self): return radians(self.max_steer_deg)
    @property
    def radius_m(self): return self.wheelbase_m / tan(self.max_steer)


# ---------------------------------------------------------------- vehicle

def servo_step(car, steer, wanted):
    """Return the mean steering angle over one tick and the angle at its end."""
    step = radians(car.servo_deg_s) * DT
    new = steer + np.clip(np.clip(wanted, -car.max_steer, car.max_steer) - steer, -step, step)
    return (steer + new) / 2, new


def steer_for(car, v, omega, steer):
    """Low-level rule: delta = atan(L omega / v); hold the angle when the car is not moving."""
    safe = np.where(np.abs(v) > 1e-3, v, 1.0)
    return np.where(np.abs(v) > 1e-3, np.arctan(car.wheelbase_m * omega / safe), steer)


class CarWorld(RealisticWorld):
    """RealisticWorld (same beacons, faults and random draws) with front-steer motion."""

    def __init__(self, scenario, realism, seed, car: Car):
        super().__init__(scenario, realism, seed)
        self.car, self.steer, self.gear = car, 0.0, 1

    def drive(self, v: float, omega: float) -> None:
        if self.done:
            raise RuntimeError("episode already ended")
        v = max(-MAX_WHEEL_SPEED_MPS, min(MAX_WHEEL_SPEED_MPS, v))
        mean, self.steer = map(float, servo_step(self.car, self.steer, float(steer_for(self.car, v, omega, self.steer))))
        if abs(v) > 1e-3:
            self.gear = 1 if v > 0 else -1
        yaw = v * tan(mean) / self.car.wheelbase_m
        half = yaw * DT / 2
        travel = v * DT * (sin(half) / half if half else 1.0)
        p = self.true_pose
        self.true_pose = Pose(p.x_m + travel * cos(p.heading_rad + half), p.y_m + travel * sin(p.heading_rad + half),
                              wrap_angle(p.heading_rad + 2 * half))
        if self.realism.drift:   # rear-wheel encoders and gyro, same error model as realism.py
            left, right = v - yaw * TRACK_M / 2, v + yaw * TRACK_M / 2
            speed = (left * self.scale_l + right * self.scale_r) / 2
            gyro = yaw + self.gyro_bias + self._rng.gauss(0, self.realism.gyro_noise_std)
            e = self.est_pose
            h = e.heading_rad + gyro * DT / 2
            self.est_pose = Pose(e.x_m + speed * DT * cos(h), e.y_m + speed * DT * sin(h),
                                 wrap_angle(e.heading_rad + gyro * DT))
            self.yaw_rate_rad_s = gyro
        else:
            self.est_pose = self.true_pose
            self.yaw_rate_rad_s = yaw
        self.tick += 1


# ---------------------------------------------------------------- paths to a point (vectorized)

def turn_then_straight(x, y, side, r, tol=0.0):
    """Length of a minimum-radius arc to `side` (+1 left) followed by a straight line to (x, y).

    Points inside the turning circle are unreachable, except within `tol` of it (a near miss)."""
    y = y * side
    d2 = x * x + (y - r) ** 2
    ok = d2 >= np.maximum(r - tol, 0.0) ** 2
    line = np.sqrt(np.maximum(d2 - r * r, 0.0))
    # the end heading a satisfies: (x, y-r) = r (sin a, -cos a) + line (cos a, sin a)
    a = np.arctan2(r * x + line * (y - r), line * x - r * (y - r)) % (2 * pi)
    a = np.where(a > 2 * pi - 1e-9, 0.0, a)
    return np.where(ok, r * a + line, np.inf)


def _forward(x, y, r, tol=0.0):
    return np.stack((turn_then_straight(x, y, 1, r, tol), turn_then_straight(x, y, -1, r, tol)), -1)


BACK = np.arange(0.1, 1.61, 0.1)
# In the current gear a miss below the arrival radius is accepted; a new manoeuvre must clear the
# circle. This hysteresis stops servo lag from flipping the car between forward and reverse.
NEAR_MISS_M = 0.75 * ARRIVAL_RADIUS_M


def plan(car: Car, x, y, gear):
    """Return (cost, first gear, first steering side) of the cheapest path; cost is in forward metres.

    Side is +1/-1 for a full-lock arc or 0 when the first piece is straight."""
    x, y, gear = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(gear))
    r, slow, pen = car.radius_m, CRUISE_MPS / car.reverse_mps, car.gear_change_m
    to_fwd, to_rev = np.where(gear < 0, pen, 0.0), np.where(gear > 0, pen, 0.0)
    fwd = _forward(x, y, r, np.where(gear > 0, NEAR_MISS_M, 0.0)) + to_fwd[..., None]                       # 2 options
    rev = _forward(-x, y, r, np.where(gear < 0, NEAR_MISS_M, 0.0)) * slow + to_rev[..., None]               # reverse all the way, 2 options
    mixed = []
    for side in (1, -1, 0):                                           # reverse arc, then forward
        turn = -side * BACK / r                                       # heading change while reversing
        if side:
            ex, ey = -r * np.sin(BACK / r), side * r * (1 - np.cos(BACK / r))
        else:
            ex, ey = -BACK, 0.0 * BACK
        dx, dy = x[..., None] - ex, y[..., None] - ey
        c, s = np.cos(turn), np.sin(turn)
        rest = _forward(c * dx + s * dy, -s * dx + c * dy, r).min(-1)
        mixed.append((rest + BACK * slow).min(-1) + pen + to_rev)
    cost = np.concatenate((fwd, rev, np.stack(mixed, -1)), -1)
    best = cost.argmin(-1)
    return np.take_along_axis(cost, best[..., None], -1)[..., 0], np.array([1, 1, -1, -1, -1, -1, -1])[best], \
        np.array([1, -1, 1, -1, 1, -1, 0])[best]


def geometric(car: Car, targets, gear):
    """Geometric command (v, omega) for each target row; shared by all baselines and the selector."""
    x, y = targets[:, 0], targets[:, 1]
    dist = np.hypot(x, y)
    _, first, side = plan(car, x, y, gear)
    kmax = 1 / car.radius_m
    speed = np.where(first > 0, np.minimum(CRUISE_MPS, 0.9 * dist), -np.minimum(car.reverse_mps, 0.9 * dist))
    err = np.where(first > 0, np.arctan2(y, x), np.arctan2(y, -x))    # bearing seen from the leading end
    track = np.clip(2.5 * err / np.maximum(np.abs(speed), 1e-6), -kmax, kmax)
    # Follow the bearing when the arc side agrees with it, otherwise full lock to the planned side.
    curve = np.where(side == 0, 0.0, np.where((np.sign(err) == side) | (np.abs(err) < 0.02), track, side * kmax))
    stop = dist <= ARRIVAL_RADIUS_M
    v = np.where(stop, 0.0, speed)
    # y grows with v^2 * curvature in both gears, so omega = v * k, and reversing with k steers to side k.
    return np.stack((v, v * curve), -1)


def project(car: Car, wheels):
    """Feasible (v, omega) for a network request given as left/right wheel speeds."""
    wheels = np.clip(wheels, -MAX_WHEEL_SPEED_MPS, MAX_WHEEL_SPEED_MPS)
    v, omega = wheels.mean(-1), (wheels[..., 1] - wheels[..., 0]) / TRACK_M
    kmax = 1 / car.radius_m
    if car.projection == "turn":
        sign = np.where(v < -0.02, -1.0, 1.0)
        need = np.minimum(np.abs(omega) / kmax, np.where(sign > 0, CRUISE_MPS, car.reverse_mps))
        v = sign * np.maximum(np.abs(v), need)
    return np.stack((v, np.clip(omega, -np.abs(v) * kmax, np.abs(v) * kmax)), -1)


def score(car: Car, commands, targets, steer, gear):
    """Score candidates [N, C, 2] on the motion of the real car, including servo lag."""
    v, omega = commands[..., 0], commands[..., 1]
    delta = np.broadcast_to(steer[:, None], v.shape)
    wanted = steer_for(car, v, omega, delta)
    x = y = h = np.zeros_like(v)
    for _ in range(LOOKAHEAD_STEPS):
        mean, delta = servo_step(car, delta, wanted)
        half = v * np.tan(mean) / car.wheelbase_m * DT / 2
        travel = v * DT * np.sinc(half / np.pi)
        x, y, h = x + travel * np.cos(h + half), y + travel * np.sin(h + half), h + 2 * half
    dx, dy = targets[:, None, 0] - x, targets[:, None, 1] - y
    dist = np.hypot(dx, dy)
    fx, fy = dx * np.cos(h) + dy * np.sin(h), -dx * np.sin(h) + dy * np.cos(h)
    if car.score == "path":
        g = np.where(np.abs(v) > 1e-3, np.sign(v), gear[:, None])
        start = np.where((g != gear[:, None]), car.gear_change_m, 0.0)
        return np.where(dist <= ARRIVAL_RADIUS_M, dist, plan(car, fx, fy, g)[0] + start)
    align = np.divide(fx, dist, out=np.ones_like(dist), where=dist > 1e-9)
    return dist + gate.HEADING_WEIGHT_M * (1 - np.clip(align, -1, 1))


# ---------------------------------------------------------------- closed loop (all controllers)

@torch.inference_mode()
def rollout(rows, make_world, estimator: str, models: dict | None, car: Car | None, batch=144, watch=None):
    """models=None: geometric command only (KF-CV, IMM, oracle). Otherwise the full PergaRallyNet."""
    out = []
    for start in range(0, len(rows), batch):
        part = rows[start:start + batch]
        worlds = [make_world(r) for r in part]
        leads = [None if estimator == "oracle" else train_kf.Tracker(estimator) for _ in worlds]
        closest = [w.distance_m for w in worlds]
        cached, smooth = [()] * len(worlds), [()] * len(worlds)
        steps = np.zeros((len(worlds), 3), int); reverse = [0] * len(worlds); shifts = [0] * len(worlds)
        active = list(range(len(worlds))); states = {n: None for n in models or {}}
        while active:
            feats, targets, seen, allow, teacher = [], [], [], [], []
            for i in active:
                w = worlds[i]; obs = w.observe()
                if models:
                    history = tuple(w.cache)
                    if history != cached[i]:
                        cached[i], smooth[i] = history, smooth_footprints(history)
                    feats.append([train_kf.features(w, obs.fresh, footprints=smooth[i])])
                if estimator == "oracle":
                    point = train_kf.oracle_lead(w)
                else:
                    predict = leads[i].refresh(w)
                    point = None if predict is None else intercept.lead_target(w, predict)
                t = None if point is None else w.relative_target(point)
                stale = t is not None and t.age_ticks >= BEACON_TICKS and hypot(t.forward_m, t.left_m) <= REUNION_RADIUS_M
                seen.append(t is not None); allow.append(t is not None and not stale)
                targets.append((t.forward_m, t.left_m) if t is not None else (0.0, 0.0))
                if car is None:
                    c = reference(replace(obs, target=t)); teacher.append((c.left_mps, c.right_mps))
            targets = np.asarray(targets); seen = np.asarray(seen); allow = np.asarray(allow)
            if car is not None:
                steer = np.array([worlds[i].steer for i in active]); gear = np.array([worlds[i].gear for i in active])
                teacher = geometric(car, targets, gear) * seen[:, None]
            teacher = np.asarray(teacher)
            choice = np.full(len(active), 2)
            chosen = teacher
            if models:
                x = torch.tensor(feats, dtype=torch.float32); cmds = []
                for name, model in models.items():
                    o, states[name] = model(x, states[name]); cmds.append(o[:, 0].numpy() * MAX_WHEEL_SPEED_MPS)
                if car is None:
                    chosen, choice = gate.select_commands(np.stack((*cmds, teacher), 1), targets, allow, teacher_margin_m=0.01)
                else:
                    cands = np.stack((*(project(car, c) for c in cmds), teacher), 1)
                    s = score(car, cands, targets, steer, gear)
                    net = s[:, :2].argmin(1)
                    use = allow & (s[np.arange(len(s)), net] <= s[:, 2] + 0.01)
                    choice = np.where(use, net, 2)
                    chosen = cands[np.arange(len(s)), choice]
            keep = []
            for slot, i in enumerate(active):
                w = worlds[i]
                if car is None:
                    w.step(WheelCommand(*chosen[slot].tolist()))
                else:
                    old = w.gear
                    w.drive(*chosen[slot].tolist()); reverse[i] += chosen[slot, 0] < -1e-3; shifts[i] += w.gear != old
                if watch is not None:
                    watch(i, w, choice[slot], chosen[slot], targets[slot])
                closest[i] = min(closest[i], w.distance_m); steps[i, choice[slot]] += 1
                if not w.done:
                    keep.append(slot)
            if len(keep) < len(active):
                for n in states:
                    states[n] = states[n].reshape(1, len(active), 2, -1)[:, keep].flatten(1, 2)
                active = [active[s] for s in keep]
        for i, (r, w) in enumerate(zip(part, worlds, strict=True)):
            out.append({**r, "reunited": w.reunited, "seconds": round(w.tick * DT, 1), "closest_m": round(closest[i], 4),
                        "bridge_steps": int(steps[i, 0]), "control_steps": int(steps[i, 1]),
                        "geometric_steps": int(steps[i, 2]), "reverse_steps": int(reverse[i]), "gear_changes": shifts[i]})
    return out


def make_factory(car, offset, factor):
    if car is None:
        return lambda r: diff_world(r, offset, factor)
    return lambda r: CarWorld(baselines.scenario(r, offset), FACTORS[factor], r["seed"] * 31 + offset, car)


def job(args):
    path, rows, factor, offset, policy, car, models_root = args
    if path.exists():
        return path.name, None, 0.0
    torch.set_num_threads(1); t0 = perf_counter()
    models, estimator = None, policy
    if policy.startswith("final_"):
        seed = policy.split("_")[1]
        from . import learned_forecast as lf
        lf.load(models_root / f"forecaster-seed-{seed}" / "forecaster.pt")
        os.environ.update(PERGA_GATE_NIS="9.21", PERGA_GATE_GAP_S="1000")   # locked protocol
        models, estimator = gate.load_models(models_root / f"policy-seed-{seed}"), "gated"
    res = [{**r, "offset_m": offset, "factor": factor, "policy": policy}
           for r in rollout(rows, make_factory(car, offset, factor), estimator, models, car)]
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    tmp.rename(path)
    return path.name, 100 * np.mean([r["reunited"] for r in res]), perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vehicle", choices=("car", "diff"), default="car")
    ap.add_argument("--wheelbase", type=float, default=0.30)
    ap.add_argument("--max-steer", type=float, default=30.0, help="degrees")
    ap.add_argument("--servo", type=float, default=200.0, help="degrees per second")
    ap.add_argument("--projection", choices=("clip", "turn"), default=Car.projection)
    ap.add_argument("--score", choices=("point", "path"), default=Car.score)
    ap.add_argument("--factors", nargs="+", default=["ideal", "delay", "outliers", "ge_loss", "drift_50", "all"])
    ap.add_argument("--policies", nargs="+", default=["kf_cv", "imm", "oracle", "final_1", "final_2", "final_3"])
    ap.add_argument("--offsets", type=int, nargs="+", default=[3, 9])
    ap.add_argument("--seeds", type=int, nargs=2, default=[1000, 1024], metavar=("START", "STOP"))
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--models", type=Path, default=Path(__file__).parent / "runs/final-10init")
    a = ap.parse_args()
    car = None if a.vehicle == "diff" else Car(a.wheelbase, a.max_steer, a.servo, projection=a.projection, score=a.score)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = rows_for(list(range(*a.seeds)))[::a.every]
    jobs = [(a.out / f"{f}-{p}-{o}m.csv", rows, f, o, p, car, a.models)
            for p in sorted(a.policies, key=lambda p: not p.startswith("final")) for f in a.factors for o in a.offsets]
    with get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for name, rate, sec in pool.imap_unordered(job, jobs, chunksize=1):
            print(name, "cached" if rate is None else f"{rate:.2f}% {sec:.0f}s", flush=True)


if __name__ == "__main__":
    main()
