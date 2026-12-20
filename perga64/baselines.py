"""Classical baselines for the expanded reunion suite (P1 revision).

Every baseline drives the rover with the same pure-pursuit tracker (`footprint.reference`)
towards an intercept point found by the same reachability search (`evaluate_intercept.lead_target`).
Only the group-motion estimator changes, except for proportional navigation, which replaces the
tracker, and the fast variants, which relax the teacher speed bound.

Estimators
- velocity_2: the paper's geometric baseline (two latest raw marks, constant velocity)
- kf_cv / kf_ca: linear Kalman filters on received marks (constant velocity / acceleration)
- imm: interacting multiple model, constant velocity + coordinated turn (EKF), state [x y vx vy w]
- oracle: true current group position and velocity (upper bound, not a deployable controller)
- pn: proportional navigation towards the kf_cv estimate
"""

import argparse
from dataclasses import replace
from itertools import product
from math import atan2, cos, hypot, sin
from pathlib import Path
import csv
import json
from multiprocessing import Pool
from time import perf_counter

import numpy as np

from . import coverage_scenarios as extra
from . import evaluate_intercept as intercept
from .evaluate_stress import make_scenario
from .footprint import ARRIVAL_RADIUS_M, BEACON_TICKS, Footprint, FootprintWorld, reference
from .simulation import DT, MAX_WHEEL_SPEED_MPS, Outage, WHEELBASE_M, WheelCommand, wrap_angle

ALL_COURSES = {course.name: course for course in extra.PATHS}
BEACON_DT = BEACON_TICKS * DT
# Nominal filter settings, fixed before evaluation (tuned on train seeds, see `tune`).
MEAS_STD_M = 0.3


def scenario(row: dict, offset: float):
    """Same construction as evaluate_two_footprint_gate.scenario (copied to avoid a torch import)."""
    course = ALL_COURSES[row["course"]]
    channel = row["channel"]
    if channel == "miss_three_after_event":
        result = make_scenario(row["seed"], course, "clean", row["noise_std_m"])
        first = (course.stress_tick // BEACON_TICKS + 1) * BEACON_TICKS
        result = replace(result, channel=replace(result.channel, outages=(Outage(first, first + 3 * BEACON_TICKS),)))
    else:
        result = make_scenario(row["seed"], course, channel, row["noise_std_m"])
    if course.name == "figure_eight":
        result = extra.FigureEightScenario(**vars(result))
    pose = result.initial_pose
    gx, gy = result.group_position(0)
    dx, dy = pose.x_m - gx, pose.y_m - gy
    scale = offset / hypot(dx, dy)
    return replace(result, initial_pose=replace(pose, x_m=pose.x_m + scale * dx, y_m=pose.y_m + scale * dy))


# ---------------------------------------------------------------- estimators

class KalmanCV:
    """Constant-velocity Kalman filter (white-noise acceleration, intensity q)."""

    def __init__(self, q: float, r: float = MEAS_STD_M):
        self.q, self.r = q, r
        self.x = None
        self.P = None
        self.tick = None

    def _F(self, dt):
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        return F

    def _Q(self, dt):
        q = self.q
        a = np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]]) * q
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = a; Q[np.ix_([1, 3], [1, 3])] = a
        return Q

    def update(self, mark: Footprint):
        z = np.array([mark.x_m, mark.y_m])
        if self.x is None:
            self.x = np.array([z[0], z[1], 0.0, 0.0])
            self.P = np.diag([self.r**2, self.r**2, 0.3**2, 0.3**2])
        else:
            dt = (mark.tick - self.tick) * DT
            F = self._F(dt)
            self.x = F @ self.x
            self.P = F @ self.P @ F.T + self._Q(dt)
            H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1
            S = H @ self.P @ H.T + self.r**2 * np.eye(2)
            K = self.P @ H.T @ np.linalg.inv(S)
            self.x = self.x + K @ (z - H @ self.x)
            self.P = (np.eye(4) - K @ H) @ self.P
        self.tick = mark.tick

    def predictor(self):
        x, t0 = self.x.copy(), self.tick

        def predict(tick):
            h = max(0, min(intercept.MAX_FORECAST_TICKS, tick - t0)) * DT
            return x[0] + x[2] * h, x[1] + x[3] * h
        return predict


class KalmanCA(KalmanCV):
    """Constant-acceleration Kalman filter (white-noise jerk, intensity q)."""

    def _F(self, dt):
        F = np.eye(6)
        for i in (0, 1):
            F[i, i + 2] = dt; F[i, i + 4] = dt * dt / 2; F[i + 2, i + 4] = dt
        return F

    def _Q(self, dt):
        q = self.q
        a = q * np.array([[dt**5 / 20, dt**4 / 8, dt**3 / 6],
                          [dt**4 / 8, dt**3 / 3, dt**2 / 2],
                          [dt**3 / 6, dt**2 / 2, dt]])
        Q = np.zeros((6, 6))
        Q[np.ix_([0, 2, 4], [0, 2, 4])] = a; Q[np.ix_([1, 3, 5], [1, 3, 5])] = a
        return Q

    def update(self, mark: Footprint):
        z = np.array([mark.x_m, mark.y_m])
        if self.x is None:
            self.x = np.array([z[0], z[1], 0, 0, 0, 0], dtype=float)
            self.P = np.diag([self.r**2, self.r**2, 0.3**2, 0.3**2, 0.05**2, 0.05**2])
            self.tick = mark.tick
            return
        dt = (mark.tick - self.tick) * DT
        F = self._F(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self._Q(dt)
        H = np.zeros((2, 6)); H[0, 0] = H[1, 1] = 1
        S = H @ self.P @ H.T + self.r**2 * np.eye(2)
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(6) - K @ H) @ self.P
        self.tick = mark.tick

    def predictor(self):
        x, t0 = self.x.copy(), self.tick

        def predict(tick):
            h = max(0, min(intercept.MAX_FORECAST_TICKS, tick - t0)) * DT
            return x[0] + x[2] * h + 0.5 * x[4] * h * h, x[1] + x[3] * h + 0.5 * x[5] * h * h
        return predict


def ct_step(x: np.ndarray, dt: float) -> np.ndarray:
    """Coordinated-turn transition on [x y vx vy w]; reduces to CV as w -> 0."""
    px, py, vx, vy, w = x
    if abs(w) < 1e-6:
        return np.array([px + vx * dt, py + vy * dt, vx, vy, w])
    s, c = sin(w * dt), cos(w * dt)
    return np.array([px + (s * vx - (1 - c) * vy) / w, py + ((1 - c) * vx + s * vy) / w,
                     c * vx - s * vy, s * vx + c * vy, w])


def ct_jacobian(x: np.ndarray, dt: float) -> np.ndarray:
    eps = 1e-5
    J = np.zeros((5, 5)); f0 = ct_step(x, dt)
    for i in range(5):
        d = np.zeros(5); d[i] = eps
        J[:, i] = (ct_step(x + d, dt) - f0) / eps
    return J


class IMM:
    """Two-model IMM: CV (w held at zero) and CT (unknown turn rate), common state [x y vx vy w]."""

    def __init__(self, q_cv: float, q_ct: float, q_w: float, p_stay: float = 0.9, r: float = MEAS_STD_M):
        self.q = (q_cv, q_ct); self.q_w = q_w; self.r = r
        self.Pi = np.array([[p_stay, 1 - p_stay], [1 - p_stay, p_stay]])
        self.mu = np.array([0.5, 0.5])
        self.xs = None; self.Ps = None; self.tick = None

    def _Q(self, m, dt):
        q = self.q[m]
        a = np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]]) * q
        Q = np.zeros((5, 5))
        Q[np.ix_([0, 2], [0, 2])] = a; Q[np.ix_([1, 3], [1, 3])] = a
        Q[4, 4] = self.q_w * dt if m == 1 else 1e-8
        return Q

    def update(self, mark: Footprint):
        z = np.array([mark.x_m, mark.y_m])
        H = np.zeros((2, 5)); H[0, 0] = H[1, 1] = 1
        R = self.r**2 * np.eye(2)
        if self.xs is None:
            x0 = np.array([z[0], z[1], 0, 0, 0.0])
            P0 = np.diag([self.r**2, self.r**2, 0.3**2, 0.3**2, 0.1**2])
            self.xs = [x0.copy(), x0.copy()]; self.Ps = [P0.copy(), P0.copy()]
            self.tick = mark.tick
            return
        dt = (mark.tick - self.tick) * DT
        # mixing
        c = self.Pi.T @ self.mu
        mix = (self.Pi * self.mu[:, None]) / c[None, :]
        x0s, P0s = [], []
        for j in range(2):
            xj = sum(mix[i, j] * self.xs[i] for i in range(2))
            Pj = sum(mix[i, j] * (self.Ps[i] + np.outer(self.xs[i] - xj, self.xs[i] - xj)) for i in range(2))
            x0s.append(xj); P0s.append(Pj)
        like = np.zeros(2)
        for j in range(2):
            x, P = x0s[j].copy(), P0s[j]
            if j == 0:
                x[4] = 0.0
                F = np.eye(5); F[0, 2] = F[1, 3] = dt; F[4, 4] = 0.0
                x = F @ x
            else:
                F = ct_jacobian(x, dt)
                x = ct_step(x, dt)
            P = F @ P @ F.T + self._Q(j, dt)
            y = z - H @ x
            S = H @ P @ H.T + R
            Si = np.linalg.inv(S)
            K = P @ H.T @ Si
            self.xs[j] = x + K @ y
            self.Ps[j] = (np.eye(5) - K @ H) @ P
            like[j] = np.exp(-0.5 * y @ Si @ y) / (2 * np.pi * np.sqrt(np.linalg.det(S)))
        mu = like * c
        self.mu = mu / mu.sum() if mu.sum() > 0 else np.array([0.5, 0.5])
        self.mu = np.clip(self.mu, 1e-4, 1); self.mu /= self.mu.sum()
        self.tick = mark.tick

    def predictor(self):
        xs = [x.copy() for x in self.xs]; mu = self.mu.copy(); t0 = self.tick
        xs[0][4] = 0.0

        def predict(tick):
            h = max(0, min(intercept.MAX_FORECAST_TICKS, tick - t0)) * DT
            p = mu[0] * ct_step(xs[0], h)[:2] + mu[1] * ct_step(xs[1], h)[:2]
            return float(p[0]), float(p[1])
        return predict


# Tuned on train seeds (see `tune`); values frozen before running the test suite.
# `python -m perga64.baselines tune` on 2026-12-19 (train seeds 0-63, 15 feasible paths, +3 m, every 4th cell).
DEFAULTS = {"kf_cv": {"q": 0.002}, "kf_ca": {"q": 0.00005},
            "imm": {"q_cv": 0.002, "q_ct": 0.002, "q_w": 0.0005}, "pn": {"pn_gain": 2.0, "pn_k": 2.5}}


def make_estimator(name: str, params: dict | None = None):
    params = {**DEFAULTS.get(name, {}), **(params or {})}
    if name in ("kf_cv", "pn"):
        return KalmanCV(params.get("q", DEFAULTS["kf_cv"]["q"]))
    if name == "kf_ca":
        return KalmanCA(params["q"])
    if name == "imm":
        return IMM(params["q_cv"], params["q_ct"], params["q_w"])
    if name == "gated":
        import os
        from . import learned_forecast as lf
        if lf._MODEL is None:
            lf.load(Path(os.environ["PERGA_FORECASTER"]))
        return lf.GatedPredictor(lf._MODEL, float(os.environ.get("PERGA_GATE_NIS", 9.21)),
                                 float(os.environ.get("PERGA_GATE_GAP_S", 10.0)))
    if name == "learned":
        import os
        from . import learned_forecast as lf
        if lf._MODEL is None:
            lf.load(Path(os.environ["PERGA_FORECASTER"]))
        return lf.LearnedPredictor(lf._MODEL)
    raise ValueError(name)


# ---------------------------------------------------------------- controllers

def lead_target_speed(world: FootprintWorld, predict, chase_speed: float) -> Footprint:
    rover_x, rover_y = world.odometry_position(world.pose.x_m, world.pose.y_m)
    for lead in range(0, intercept.MAX_LEAD_TICKS + 1, intercept.LEAD_STEP_TICKS):
        x, y = predict(world.tick + lead)
        if hypot(x - rover_x, y - rover_y) <= chase_speed * lead * DT:
            break
    return Footprint(world.cache[-1].tick if world.cache else world.tick, x, y)


def pursuit(target, max_speed: float) -> WheelCommand:
    """footprint.reference with a configurable forward-speed cap."""
    if target is None:
        return WheelCommand(0.0, 0.0)
    distance = hypot(target.forward_m, target.left_m)
    if distance <= ARRIVAL_RADIUS_M:
        return WheelCommand(0.0, 0.0)
    error = atan2(target.left_m, target.forward_m)
    speed = min(max_speed, 0.9 * distance) * max(0.0, cos(error))
    differential = max(-1.0, min(1.0, 2.5 * error)) * WHEELBASE_M
    return WheelCommand(speed - differential / 2, speed + differential / 2)


class PN:
    """Proportional navigation on the estimated current group position.

    Turn rate = N * (world-frame line-of-sight rate) + k * heading error; the heading term
    handles the large initial heading errors that pure PN cannot recover from."""

    def __init__(self, gain: float = 3.0, heading_gain: float = 1.0, cruise: float = 0.47):
        self.gain, self.k, self.cruise = gain, heading_gain, cruise
        self.prev_los = None

    def __call__(self, forward: float, left: float, heading: float) -> WheelCommand:
        dist = hypot(forward, left)
        error = atan2(left, forward)
        los = wrap_angle(heading + error)
        los_rate = 0.0 if self.prev_los is None else wrap_angle(los - self.prev_los) / DT
        self.prev_los = los
        if dist <= ARRIVAL_RADIUS_M:
            return WheelCommand(0.0, 0.0)
        omega = max(-1.0, min(1.0, self.gain * los_rate + self.k * error))
        speed = min(self.cruise, 0.9 * dist) * max(0.0, cos(error))
        d = omega * WHEELBASE_M
        return WheelCommand(speed - d / 2, speed + d / 2)


def rollout(scn, policy: str, params: dict | None = None, world: FootprintWorld | None = None) -> dict:
    world = FootprintWorld(scn) if world is None else world
    params = params or {}
    max_speed = params.get("max_speed", 0.47)
    chase = params.get("chase_speed", intercept.CHASE_SPEED_MPS)
    estimator = None if policy in ("velocity_2", "oracle") else make_estimator(
        "kf_cv" if policy == "pn" else policy.removesuffix("_fast"), params)
    pn = PN(params.get("pn_gain", DEFAULTS["pn"]["pn_gain"]), params.get("pn_k", DEFAULTS["pn"]["pn_k"])) if policy == "pn" else None
    seen = -1
    predict = None
    closest = world.distance_m
    while not world.done:
        obs = world.observe()
        if policy == "oracle":
            t = world.tick
            g0 = world.odometry_position(*scn.group_position(t))
            g1 = world.odometry_position(*scn.group_position(t + 1))
            vx, vy = (g1[0] - g0[0]) / DT, (g1[1] - g0[1]) / DT
            predict = lambda tick, g0=g0, vx=vx, vy=vy, t=t: (g0[0] + vx * (tick - t) * DT, g0[1] + vy * (tick - t) * DT)
        elif world.cache and world.cache[-1].tick != seen:
            seen = world.cache[-1].tick
            if policy.startswith("velocity_2"):
                predict = intercept.forecast(tuple(world.cache)[-2:], "velocity_2")
            else:
                estimator.update(world.cache[-1])
                predict = estimator.predictor()
        if predict is None or (policy != "oracle" and not world.cache):
            command = WheelCommand(0.0, 0.0)
        else:
            if pn is not None:
                x, y = predict(world.tick)
                target = world.relative_target(Footprint(world.tick, x, y))
                heading = world.pose.heading_rad - scn.initial_pose.heading_rad
                command = pn(target.forward_m, target.left_m, heading)
            else:
                lead = lead_target_speed(world, predict, chase)
                command = pursuit(world.relative_target(lead), max_speed)
        world.step(command)
        closest = min(closest, world.distance_m)
    return {"policy": policy, "reunited": world.reunited, "seconds": round(world.tick * DT, 1),
            "closest_m": round(closest, 4)}


# ---------------------------------------------------------------- suite

def manifest(courses, channels, noises, seeds):
    return [{"course": c, "channel": ch, "noise_std_m": n, "seed": s}
            for c, ch, n, s in product(courses, channels, noises, seeds)]


def _job(args):
    row, offset, policy, params = args
    return {**row, "offset_m": offset, **rollout(scenario(row, offset), policy, params)}


POLICY_PARAMS = {
    "velocity_2": {}, "kf_cv": {}, "kf_ca": {}, "imm": {}, "pn": {}, "oracle": {}, "learned": {},
    "velocity_2_fast": {"max_speed": 0.55, "chase_speed": 0.50},
    "imm_fast": {"max_speed": 0.55, "chase_speed": 0.50},
}


def run_suite(out: Path, policies, seeds, offsets, workers: int) -> None:
    rows = manifest([c.name for c in extra.PATHS], extra.DELIVERY, extra.NOISES, seeds)
    out.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        for policy in policies:
            for offset in offsets:
                path = out / f"{policy}-{offset}m.csv"
                if path.exists():
                    continue
                t0 = perf_counter()
                res = pool.map(_job, [(r, offset, policy.removesuffix("_fast") if policy == "velocity_2_fast" else policy,
                                       POLICY_PARAMS[policy]) for r in rows], chunksize=16)
                for r in res:
                    r["policy"] = policy
                with path.open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
                ok = sum(r["reunited"] for r in res)
                print(policy, offset, f"{ok}/{len(res)}", f"{perf_counter() - t0:.0f}s", flush=True)


def tune(workers: int) -> None:
    """Grid-search filter noise on train seeds 0-63 over the 16 paths at +3 m (no test seeds used)."""
    rows = manifest([c.name for c in extra.PATHS if c.name != "fast_straight"], extra.DELIVERY, extra.NOISES,
                    list(range(0, 64)))
    rows = rows[::4]
    grids = {"kf_cv": [{"q": q} for q in (0.0005, 0.002, 0.008, 0.03)],
             "kf_ca": [{"q": q} for q in (0.00005, 0.0002, 0.001, 0.005)],
             "imm": [{"q_cv": a, "q_ct": b, "q_w": c} for a in (0.0005, 0.002) for b in (0.002, 0.008)
                     for c in (0.0005, 0.002, 0.008)],
             "pn": [{"pn_gain": g, "pn_k": k} for g in (2.0, 3.0, 4.0) for k in (0.7, 1.0, 1.5, 2.5)]}
    result = {}
    with Pool(workers) as pool:
        for name, grid in grids.items():
            scores = []
            for p in grid:
                res = pool.map(_job, [(r, 3, name, p) for r in rows], chunksize=8)
                ok = np.mean([r["reunited"] for r in res]); t = np.mean([r["seconds"] for r in res])
                scores.append((ok, -t, p)); print(name, p, f"{ok:.4f}", f"{t:.2f}", flush=True)
            best = max(scores, key=lambda s: (s[0], s[1]))
            result[name] = best[2]
    print(json.dumps(result))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("tune"); t.add_argument("--workers", type=int, default=4)
    r = sub.add_parser("run")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--policies", nargs="+", default=list(POLICY_PARAMS))
    r.add_argument("--seeds", type=int, nargs="+", default=list(extra.SEEDS))
    r.add_argument("--offsets", type=int, nargs="+", default=list(extra.OFFSETS))
    r.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.mode == "tune":
        tune(a.workers)
    else:
        run_suite(a.out, a.policies, a.seeds, a.offsets, a.workers)


if __name__ == "__main__":
    main()
