"""Differential-drive reunion task with precomputed burst loss."""

from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, pi, sin
from random import Random

DT = 0.1
EPISODE_TICKS = 750
CALL_TICKS = 15
REPLY_DELAY_TICKS = 3
WHEELBASE_M = 0.32
MAX_WHEEL_SPEED_MPS = 0.55
REUNION_RADIUS_M = 0.45
BEARING_NOISE_STD_RAD = 0.35


def wrap_angle(angle: float) -> float:
    return atan2(sin(angle), cos(angle))


@dataclass(frozen=True)
class Pose:
    x_m: float
    y_m: float
    heading_rad: float


@dataclass(frozen=True)
class Outage:
    start_tick: int
    end_tick: int

    def contains(self, tick: int) -> bool:
        return self.start_tick <= tick < self.end_tick


@dataclass(frozen=True)
class Scenario:
    seed: int
    initial_pose: Pose
    outages: tuple[Outage, ...]
    bearing_noise_by_tick: tuple[float | None, ...]

    @classmethod
    def from_seed(cls, seed: int) -> "Scenario":
        streams = Random(seed)
        layout_rng = Random(streams.getrandbits(64))
        outage_rng = Random(streams.getrandbits(64))
        noise_rng = Random(streams.getrandbits(64))

        distance = layout_rng.uniform(5.0, 12.0)
        angle = layout_rng.uniform(-pi, pi)
        pose = Pose(distance * cos(angle), distance * sin(angle), layout_rng.uniform(-pi, pi))

        outages = []
        tick = outage_rng.randint(30, 60)
        while tick < EPISODE_TICKS:
            outage = Outage(tick, tick + outage_rng.randint(20, 50))
            outages.append(outage)
            tick = outage.end_tick + outage_rng.randint(30, 60)

        noise_by_tick: list[float | None] = [None] * EPISODE_TICKS
        for reply_tick in range(REPLY_DELAY_TICKS, EPISODE_TICKS, CALL_TICKS):
            sample = noise_rng.gauss(0.0, BEARING_NOISE_STD_RAD)
            if not any(outage.contains(reply_tick) for outage in outages):
                noise_by_tick[reply_tick] = sample

        return cls(seed, pose, tuple(outages), tuple(noise_by_tick))


@dataclass(frozen=True)
class Observation:
    bearing_rad: float | None
    yaw_rate_rad_s: float

    @property
    def has_reply(self) -> bool:
        return self.bearing_rad is not None


@dataclass(frozen=True)
class WheelCommand:
    left_mps: float
    right_mps: float


def advance_pose(pose: Pose, command: WheelCommand) -> tuple[Pose, WheelCommand, float]:
    """Integrate the clipped differential-drive command for one simulation tick."""
    if not (isfinite(command.left_mps) and isfinite(command.right_mps)):
        raise ValueError("wheel commands must be finite")
    left = max(-MAX_WHEEL_SPEED_MPS, min(MAX_WHEEL_SPEED_MPS, command.left_mps))
    right = max(-MAX_WHEEL_SPEED_MPS, min(MAX_WHEEL_SPEED_MPS, command.right_mps))
    speed = (left + right) / 2
    yaw_rate = (right - left) / WHEELBASE_M
    half_turn = yaw_rate * DT / 2
    travel = speed * DT
    if half_turn:
        travel *= sin(half_turn) / half_turn
    midpoint_heading = pose.heading_rad + half_turn
    next_pose = Pose(
        pose.x_m + travel * cos(midpoint_heading),
        pose.y_m + travel * sin(midpoint_heading),
        wrap_angle(pose.heading_rad + 2 * half_turn),
    )
    return next_pose, WheelCommand(left, right), yaw_rate


class Simulator:
    """The group is stationary at the origin. Only observation reaches the policy."""

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.pose = scenario.initial_pose
        self.tick = 0
        self.yaw_rate_rad_s = 0.0

    @property
    def distance_m(self) -> float:
        return hypot(self.pose.x_m, self.pose.y_m)

    @property
    def reunited(self) -> bool:
        return self.distance_m <= REUNION_RADIUS_M

    @property
    def done(self) -> bool:
        return self.reunited or self.tick >= EPISODE_TICKS

    def observe(self) -> Observation:
        if self.done:
            raise RuntimeError("episode already ended")
        noise = self.scenario.bearing_noise_by_tick[self.tick]
        bearing = None
        if noise is not None:
            bearing = wrap_angle(
                atan2(-self.pose.y_m, -self.pose.x_m) - self.pose.heading_rad + noise
            )
        return Observation(bearing, self.yaw_rate_rad_s)

    def step(self, command: WheelCommand) -> WheelCommand:
        """Apply a command and return the actual clipped wheel speeds."""
        if self.done:
            raise RuntimeError("episode already ended")
        self.pose, applied, self.yaw_rate_rad_s = advance_pose(self.pose, command)
        self.tick += 1
        return applied


class ReferencePilot:
    """Follow intermittent bearings using only local yaw odometry."""

    def __init__(self):
        self.heading_rad = 0.0
        self.group_heading_rad: float | None = None

    def __call__(self, observation: Observation) -> WheelCommand:
        self.heading_rad = wrap_angle(self.heading_rad + observation.yaw_rate_rad_s * DT)
        if observation.bearing_rad is not None:
            measured = wrap_angle(self.heading_rad + observation.bearing_rad)
            if self.group_heading_rad is None:
                self.group_heading_rad = measured
            else:
                innovation = wrap_angle(measured - self.group_heading_rad)
                self.group_heading_rad = wrap_angle(self.group_heading_rad + 0.65 * innovation)

        if self.group_heading_rad is None:
            return WheelCommand(0.0, 0.0)

        error = wrap_angle(self.group_heading_rad - self.heading_rad)
        speed = 0.45 * max(0.0, cos(error))
        half_wheel_delta = 2.2 * error * WHEELBASE_M / 2
        return WheelCommand(speed - half_wheel_delta, speed + half_wheel_delta)
