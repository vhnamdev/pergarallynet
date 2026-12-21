"""Check front-steering commands before PX4 actuation."""

import unittest

from .basic_rover import plan


class BasicRoverTests(unittest.TestCase):
    def test_maneuvers_use_forward_speed_for_turns(self):
        for action, expected in {
            "forward": (0.22, 0.0), "reverse": (-0.22, 0.0),
            "left": (0.22, -0.5), "right": (0.22, 0.5), "stop": (0.0, 0.0),
        }.items():
            with self.subTest(action=action):
                self.assertEqual(plan(action, 0.22, 15.0, 30.0, 0.30), expected)

    def test_speed_and_steering_limits(self):
        self.assertEqual(plan("left", 0.8, 45.0, 30.0, 0.30), (0.30, -1.0))
        self.assertEqual(plan("reverse", 0.8, 45.0, 30.0, 0.30), (-0.30, 0.0))
