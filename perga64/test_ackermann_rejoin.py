"""Check the curvature projection applied after the reunion stop guard."""

import unittest
from math import radians, tan

from .drive_feed import DriveIntent, ZERO_WHEELS
from .px4_rover import AckermannGeometry, RoverLimits
from .simulation import WheelCommand


class AckermannRejoinTests(unittest.TestCase):
    def setUp(self):
        self.geometry = AckermannGeometry(0.50, radians(30), 0.16)

    def test_feasible_turn_preserves_angular_rate_in_forward_and_reverse(self):
        for speed in (0.3, -0.3):
            actual_speed, normalized = self.geometry.from_twist(speed, 0.2)
            self.assertEqual(actual_speed, speed)
            yaw = actual_speed * tan(normalized * self.geometry.max_steer_rad) / self.geometry.axle_spacing_m
            self.assertAlmostEqual(yaw, 0.2)

    def test_infeasible_curvature_is_clamped_and_pivot_uses_an_arc(self):
        self.assertEqual(self.geometry.from_twist(0.3, -1.0), (0.3, -1.0))
        self.assertEqual(self.geometry.from_twist(0.0, 0.8), (0.16, 1.0))

    def test_stop_guard_does_not_start_a_crawl(self):
        limits = RoverLimits(0.32, 0.35, 0.8, 0.65, 0.25, 0.3)
        for intent in (DriveIntent(ZERO_WHEELS, None, None),
                       DriveIntent(WheelCommand(0.3, -0.3), 0.7, 0.0)):
            self.assertEqual(self.geometry.from_twist(*limits.setpoint(intent)), (0.0, 0.0))
