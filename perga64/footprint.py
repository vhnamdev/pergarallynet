"""Circular moving-group simulation with a cache of intermittent position beacons."""

from collections import deque
from dataclasses import dataclass
from math import atan2, copysign, cos, hypot, pi, sin
from random import Random
from typing import Literal

from .simulation import (
    DT,
    EPISODE_TICKS,
    MAX_WHEEL_SPEED_MPS,
    REUNION_RADIUS_M,
    WHEELBASE_M,
    Pose,
    Scenario,
    WheelCommand,
    advance_pose,
)

BEACON_TICKS = 50
CACHE_SIZE = 6
MAX_AGE_TICKS = BEACON_TICKS * CACHE_SIZE
FOOTPRINT_FEATURES = 6
ARRIVAL_RADIUS_M = 0.20
GROUP_SPEED_MPS = 0.23
S_CURVE_ARC_SECONDS = 20.0

Route = Literal["latest", "fifo"]
GroupPath = Literal["circle", "s_curve"]


@dataclass(frozen=True)
class FootprintScenario:
    channel: Scenario
    radius_m: float
    starting_angle_rad: float
    angular_rate_rad_s: float
    initial_pose: Pose
    path: GroupPath = "circle"

    @classmethod
    def from_seed(cls, seed: int, *, path: GroupPath = "circle") -> "FootprintScenario":
        channel = Scenario.from_seed(seed)
        rng = Random(seed + 91_538)
        radius = rng.uniform(3.0, 5.0)
        angle = rng.uniform(-pi, pi)
        direction = rng.choice((-1, 1))
        rover_angle = angle - direction * rng.uniform(0.8, 2.0)
        rover_radius = radius + rng.uniform(-0.6, 0.6)
        rover = Pose(rover_radius * cos(rover_angle), rover_radius * sin(rover_angle),
                     rng.uniform(-pi, pi))
        return cls(channel, radius, angle, direction * GROUP_SPEED_MPS / radius, rover, path)

    def beacon_available(self, tick: int) -> bool:
        return tick % BEACON_TICKS == 0 and not any(
            outage.contains(tick) for outage in self.channel.outages
        )

    def group_position(self, tick: int) -> tuple[float, float]:
        seconds = tick * DT
        if self.path == "circle" or seconds <= S_CURVE_ARC_SECONDS:
            angle = self.starting_angle_rad + self.angular_rate_rad_s * seconds
            return self.radius_m * cos(angle), self.radius_m * sin(angle)

        # Reverse curvature at the first join, then continue tangentially after the second arc.
        angle = self.starting_angle_rad + self.angular_rate_rad_s * S_CURVE_ARC_SECONDS
        x, y = self.radius_m * cos(angle), self.radius_m * sin(angle)
        heading = angle + copysign(pi / 2, self.angular_rate_rad_s)
        second_rate = -self.angular_rate_rad_s
        second_seconds = min(seconds - S_CURVE_ARC_SECONDS, S_CURVE_ARC_SECONDS)
        end_heading = heading + second_rate * second_seconds
        x += GROUP_SPEED_MPS / second_rate * (sin(end_heading) - sin(heading))
        y += GROUP_SPEED_MPS / second_rate * (cos(heading) - cos(end_heading))
        straight_seconds = max(0.0, seconds - 2 * S_CURVE_ARC_SECONDS)
        return (x + GROUP_SPEED_MPS * straight_seconds * cos(end_heading),
                y + GROUP_SPEED_MPS * straight_seconds * sin(end_heading))


    def beacon_position(self, tick: int) -> tuple[float, float]:
        return self.group_position(tick)


@dataclass(frozen=True)
class Footprint:
    tick: int
    x_m: float
    y_m: float


@dataclass(frozen=True)
class Target:
    forward_m: float
    left_m: float
    age_ticks: int


@dataclass(frozen=True)
class FootprintObservation:
    target: Target | None
    fresh: bool
    yaw_rate_rad_s: float


class FootprintWorld:
    """Ideal beacon positions in the rover's initial odometry frame, with burst losses."""

    def __init__(self, scenario: FootprintScenario, *, route: Route = "latest"):
        self.scenario = scenario
        self.pose = scenario.initial_pose
        self.route = route
        self.tick = 0
        self.yaw_rate_rad_s = 0.0
        self.cache: deque[Footprint] = deque(maxlen=CACHE_SIZE)
        self.beacons_received = 0
        self.last_received_tick = -1

    @property
    def distance_m(self) -> float:
        gx, gy = self.scenario.group_position(self.tick)
        return hypot(gx - self.pose.x_m, gy - self.pose.y_m)

    @property
    def reunited(self) -> bool:
        return self.distance_m <= REUNION_RADIUS_M

    @property
    def done(self) -> bool:
        return self.reunited or self.tick >= EPISODE_TICKS

    def odometry_position(self, x_m: float, y_m: float) -> tuple[float, float]:
        origin = self.scenario.initial_pose
        dx, dy = x_m - origin.x_m, y_m - origin.y_m
        c, s = cos(origin.heading_rad), sin(origin.heading_rad)
        return c * dx + s * dy, -s * dx + c * dy

    def relative_target(self, footprint: Footprint) -> Target:
        x, y = self.odometry_position(self.pose.x_m, self.pose.y_m)
        dx, dy = footprint.x_m - x, footprint.y_m - y
        heading = self.pose.heading_rad - self.scenario.initial_pose.heading_rad
        c, s = cos(heading), sin(heading)
        return Target(c * dx + s * dy, -s * dx + c * dy, self.tick - footprint.tick)

    def observe(self) -> FootprintObservation:
        if self.done:
            raise RuntimeError("episode already ended")
        if self.last_received_tick != self.tick and self.scenario.beacon_available(self.tick):
            position = self.odometry_position(*self.scenario.beacon_position(self.tick))
            self.cache.append(Footprint(self.tick, *position))
            self.last_received_tick = self.tick
            self.beacons_received += 1
        while self.cache and self.tick - self.cache[0].tick >= MAX_AGE_TICKS:
            self.cache.popleft()
        target = None
        if self.route == "latest" and self.cache:
            target = self.relative_target(self.cache[-1])
        if self.route == "fifo":
            while self.cache:
                target = self.relative_target(self.cache[0])
                if hypot(target.forward_m, target.left_m) > ARRIVAL_RADIUS_M:
                    break
                self.cache.popleft()
                target = None
        return FootprintObservation(target, self.last_received_tick == self.tick,
                                    self.yaw_rate_rad_s)

    def step(self, command: WheelCommand) -> WheelCommand:
        if self.done:
            raise RuntimeError("episode already ended")
        self.pose, applied, self.yaw_rate_rad_s = advance_pose(self.pose, command)
        self.tick += 1
        return applied


def encode(observation: FootprintObservation) -> tuple[tuple[float, ...], tuple[float, ...]]:
    target = observation.target
    forward = 0.0 if target is None else target.forward_m / 10.0
    left = 0.0 if target is None else target.left_m / 10.0
    age = 0.0 if target is None else target.age_ticks / MAX_AGE_TICKS
    yaw = observation.yaw_rate_rad_s / (2 * MAX_WHEEL_SPEED_MPS / WHEELBASE_M)
    flags = float(target is not None), float(observation.fresh)
    return (*flags, forward, left, age, yaw), (*flags, forward, -left, age, -yaw)


def reference(observation: FootprintObservation) -> WheelCommand:
    target = observation.target
    if target is None:
        return WheelCommand(0.0, 0.0)
    distance = hypot(target.forward_m, target.left_m)
    if distance <= ARRIVAL_RADIUS_M:
        return WheelCommand(0.0, 0.0)
    error = atan2(target.left_m, target.forward_m)
    speed = min(0.47, 0.9 * distance) * max(0.0, cos(error))
    differential = max(-1.0, min(1.0, 2.5 * error)) * WHEELBASE_M
    return WheelCommand(speed - differential / 2, speed + differential / 2)
