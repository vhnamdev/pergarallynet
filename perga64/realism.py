"""Model-mismatch factors for the reunion simulator (P2, step 1).

`RealisticWorld` keeps the true rover pose for scoring and exposes an *estimated* pose through
`pose`, so every existing controller (geometry, Kalman baselines, hybrid) automatically acts on
drifting odometry without code changes. Factors, each switchable:

- drift: per-episode wheel-speed scale errors and gyro bias plus white noise; the rover dead-reckons
  from the noisy wheel and gyro readings, so its believed position and heading drift from the truth
- delay: each beacon (timestamped at send time) arrives 0-`max_delay_s` later, possibly out of order
- outliers: with probability `outlier_p` a beacon's position error is multiplied by `outlier_scale`
  (multipath-like heavy tails)
- ge_loss: Gilbert-Elliott two-state burst loss per beacon slot, replacing the delivery regime
"""

from dataclasses import dataclass, field
from math import cos, hypot, sin
from random import Random

from .footprint import BEACON_TICKS, MAX_AGE_TICKS, Footprint, FootprintWorld
from .simulation import DT, EPISODE_TICKS, REUNION_RADIUS_M, WHEELBASE_M, Pose, WheelCommand, advance_pose, wrap_angle


@dataclass(frozen=True)
class Realism:
    drift: bool = False
    wheel_scale_std: float = 0.01      # per-wheel speed scale error (1 sigma)
    gyro_bias_std: float = 0.002       # rad/s, per episode (MEMS-gyro class)
    gyro_noise_std: float = 0.005      # rad/s, per tick
    delay: bool = False
    max_delay_s: float = 3.0
    outliers: bool = False
    outlier_p: float = 0.15
    outlier_scale: float = 6.0
    ge_loss: bool = False
    ge_good_to_bad: float = 0.2
    ge_bad_to_good: float = 0.35
    ge_loss_good: float = 0.05
    ge_loss_bad: float = 0.85

    @property
    def name(self) -> str:
        parts = [k for k in ("drift", "delay", "outliers", "ge_loss") if getattr(self, k)]
        return "+".join(parts) or "ideal"


FACTORS = {
    "ideal": Realism(),
    "drift": Realism(drift=True),
    "delay": Realism(delay=True),
    "outliers": Realism(outliers=True),
    "ge_loss": Realism(ge_loss=True),
    "all": Realism(drift=True, delay=True, outliers=True, ge_loss=True),
}
# Drift severity sweep (fractions of the default drift magnitudes).
for _k in (0.25, 0.5):
    FACTORS[f"drift_{int(_k * 100)}"] = Realism(drift=True, wheel_scale_std=0.01 * _k,
                                               gyro_bias_std=0.002 * _k, gyro_noise_std=0.005 * _k)


class RealisticWorld(FootprintWorld):
    def __init__(self, scenario, realism: Realism, seed: int):
        super().__init__(scenario)
        self.realism = realism
        rng = Random(seed * 7919 + 17)
        self._rng = Random(rng.getrandbits(64))
        self.true_pose = scenario.initial_pose
        self.est_pose = scenario.initial_pose
        self.scale_l = 1 + (rng.gauss(0, realism.wheel_scale_std) if realism.drift else 0)
        self.scale_r = 1 + (rng.gauss(0, realism.wheel_scale_std) if realism.drift else 0)
        self.gyro_bias = rng.gauss(0, realism.gyro_bias_std) if realism.drift else 0.0
        # precompute beacon fate per slot: delivered?, delay ticks, outlier factor
        slots = EPISODE_TICKS // BEACON_TICKS + 1
        self.arrivals: dict[int, list[int]] = {}
        state_bad = False
        for k in range(slots):
            send = k * BEACON_TICKS
            if realism.ge_loss:
                state_bad = (rng.random() < realism.ge_good_to_bad) if not state_bad else (rng.random() >= realism.ge_bad_to_good)
                lost = rng.random() < (realism.ge_loss_bad if state_bad else realism.ge_loss_good)
                delivered = not lost
            else:
                delivered = scenario.beacon_available(send)
            delay = round(rng.uniform(0, realism.max_delay_s) / DT) if realism.delay else 0
            factor = realism.outlier_scale if (realism.outliers and rng.random() < realism.outlier_p) else 1.0
            if delivered:
                self.arrivals.setdefault(send + delay, []).append((send, factor))
        self._yaw_measured = 0.0

    # Controllers see the estimated pose.
    @property
    def pose(self) -> Pose:
        return self.est_pose

    @pose.setter
    def pose(self, value: Pose) -> None:  # FootprintWorld.__init__ assigns pose
        self.est_pose = value
        self.true_pose = value

    @property
    def distance_m(self) -> float:
        gx, gy = self.scenario.group_position(self.tick)
        return hypot(gx - self.true_pose.x_m, gy - self.true_pose.y_m)

    @property
    def reunited(self) -> bool:
        return self.distance_m <= REUNION_RADIUS_M

    def _beacon(self, send: int, factor: float) -> Footprint:
        gx, gy = self.scenario.group_position(send)
        bx, by = self.scenario.beacon_position(send)  # includes the scenario's Gaussian error
        x, y = gx + factor * (bx - gx), gy + factor * (by - gy)
        return Footprint(send, *self.odometry_position(x, y))

    def observe(self):
        from .footprint import FootprintObservation
        if self.done:
            raise RuntimeError("episode already ended")
        fresh = False
        if self.last_received_tick != self.tick and self.tick in self.arrivals:
            for send, factor in self.arrivals[self.tick]:
                if self.tick - send < MAX_AGE_TICKS:
                    marks = list(self.cache) + [self._beacon(send, factor)]
                    marks.sort(key=lambda m: m.tick)
                    self.cache.clear(); self.cache.extend(marks[-self.cache.maxlen:])
                    self.beacons_received += 1
                    fresh = True
            self.last_received_tick = self.tick
        while self.cache and self.tick - self.cache[0].tick >= MAX_AGE_TICKS:
            self.cache.popleft()
        target = self.relative_target(self.cache[-1]) if self.cache else None
        return FootprintObservation(target, fresh, self.yaw_rate_rad_s)

    def step(self, command: WheelCommand) -> WheelCommand:
        if self.done:
            raise RuntimeError("episode already ended")
        true_next, applied, yaw_true = advance_pose(self.true_pose, command)
        self.true_pose = true_next
        if self.realism.drift:
            measured = WheelCommand(applied.left_mps * self.scale_l, applied.right_mps * self.scale_r)
            speed = (measured.left_mps + measured.right_mps) / 2
            gyro = yaw_true + self.gyro_bias + self._rng.gauss(0, self.realism.gyro_noise_std)
            heading = self.est_pose.heading_rad + gyro * DT / 2
            self.est_pose = Pose(self.est_pose.x_m + speed * DT * cos(heading),
                                 self.est_pose.y_m + speed * DT * sin(heading),
                                 wrap_angle(self.est_pose.heading_rad + gyro * DT))
            self.yaw_rate_rad_s = gyro
        else:
            self.est_pose = true_next
            self.yaw_rate_rad_s = yaw_true
        self.tick += 1
        return applied
