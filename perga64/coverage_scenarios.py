"""Additional ground-robot reunion stress scenarios and the new coverage seed set."""

from dataclasses import dataclass
from math import atan2, cos, pi, sin

from .evaluate_stress import CHANNELS, COURSES, Course, Event, StressScenario
from .footprint import GROUP_SPEED_MPS
from .simulation import DT

SEEDS = tuple(range(3500, 3516))
OFFSETS = (3, 9)
NOISES = (0.0, 0.25, 0.5)
DELIVERY = (*CHANNELS, "miss_three_after_event")
PATHS = (
    *COURSES,
    Course("figure_eight", straight_segments=False, stress_tick=200),
    Course("double_turn", events=(Event(155, 90), Event(195, -135)), stress_tick=155),
    Course("repeated_stop_go", events=(Event(75, speed_mps=0.0), Event(175, speed_mps=GROUP_SPEED_MPS),
                                      Event(250, speed_mps=0.0), Event(320, speed_mps=0.32)),
           stress_tick=175),
    Course("fast_straight", events=(Event(75, speed_mps=0.43),)),
)


@dataclass(frozen=True)
class FigureEightScenario(StressScenario):
    """Smooth figure eight with a target speed capped at the standard nominal speed."""

    def group_position(self, tick: int) -> tuple[float, float]:
        radius = 0.35 * self.radius_m
        phase = tick * DT * GROUP_SPEED_MPS / (2**0.5 * radius)
        x = radius * sin(phase)
        y = 0.5 * radius * sin(2 * phase)
        direction = 1 if self.angular_rate_rad_s > 0 else -1
        heading = self.starting_angle_rad + direction * pi / 2
        rotation = heading - atan2(direction, 1)
        y *= direction
        base_x, base_y = super().group_position(0)
        return (base_x + x * cos(rotation) - y * sin(rotation),
                base_y + x * sin(rotation) + y * cos(rotation))
