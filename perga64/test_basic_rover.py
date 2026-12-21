"""Check left/right wheel pairing and PX4 yaw signs before actuation."""

import unittest

from .basic_rover import plan


class BasicRoverTests(unittest.TestCase):
    def test_motion_signs_and_wheel_pairing(self):
        for action, expected_signs in {
            "forward": (1, 1), "reverse": (-1, -1),
            "left": (-1, 1), "right": (1, -1), "stop": (0, 0),
        }.items():
            with self.subTest(action=action):
                wheels, (speed, yaw) = plan(action, 0.32, 0.22, 0.55, 0.30, 0.75)
                left, right = wheels["front_left"], wheels["front_right"]
                self.assertEqual(left, wheels["rear_left"])
                self.assertEqual(right, wheels["rear_right"])
                self.assertEqual(tuple((v > 0) - (v < 0) for v in (left, right)), expected_signs)
                self.assertAlmostEqual((left + right) / 2, speed)
                self.assertAlmostEqual((left - right) / 0.32, yaw)

    def test_preview_reflects_clamped_setpoints(self):
        wheels, (speed, yaw) = plan("forward", 0.32, 2.0, 0.55, 0.30, 0.75)
        self.assertAlmostEqual(speed, 0.30)
        self.assertEqual(yaw, 0.0)
        for wheel_speed in wheels.values():
            self.assertAlmostEqual(wheel_speed, 0.30)
        _, (speed, yaw) = plan("right", 0.32, 0.22, 2.0, 0.30, 0.75)
        self.assertEqual(speed, 0.0)
        self.assertAlmostEqual(yaw, 0.75)
