"""Checks for instantaneous turns, beacon failures, and paired noise."""

from math import atan2, hypot, pi
import unittest

from .evaluate_stress import COURSES, make_scenario
from .footprint import GROUP_SPEED_MPS
from .simulation import DT, wrap_angle


class StressTests(unittest.TestCase):
    def test_ninety_degree_turn_happens_between_beacons(self):
        course = next(course for course in COURSES if course.name == "turn_90_mid")
        scenario = make_scenario(1000, course, "clean", 0.0)
        before = scenario.group_position(74)
        at_turn = scenario.group_position(75)
        after = scenario.group_position(76)
        dx, dy = (new - old for new, old in zip(at_turn, before, strict=True))
        nx, ny = (new - old for new, old in zip(after, at_turn, strict=True))
        self.assertAlmostEqual(abs(wrap_angle(atan2(ny, nx) - atan2(dy, dx))), pi / 2)
        self.assertAlmostEqual(hypot(dx, dy) / DT, GROUP_SPEED_MPS)
        self.assertAlmostEqual(hypot(nx, ny) / DT, GROUP_SPEED_MPS)
        self.assertTrue(scenario.beacon_available(50))
        self.assertFalse(scenario.beacon_available(75))
        self.assertTrue(scenario.beacon_available(100))

    def test_forced_outage_drops_two_beacons_after_turn(self):
        course = next(course for course in COURSES if course.name == "turn_90_mid")
        scenario = make_scenario(1000, course, "miss_two_after_event", 0.0)
        self.assertTrue(scenario.beacon_available(50))
        self.assertFalse(scenario.beacon_available(100))
        self.assertFalse(scenario.beacon_available(150))
        self.assertTrue(scenario.beacon_available(200))

    def test_beacon_noise_changes_observation_only(self):
        course = next(course for course in COURSES if course.name == "turn_90_mid")
        ideal = make_scenario(1000, course, "bursts", 0.0)
        noisy = make_scenario(1000, course, "bursts", 0.25)
        self.assertEqual(ideal.group_position(100), noisy.group_position(100))
        self.assertEqual(ideal.beacon_available(100), noisy.beacon_available(100))
        self.assertEqual(ideal.beacon_position(100), ideal.group_position(100))
        self.assertNotEqual(ideal.beacon_position(100), noisy.beacon_position(100))
        self.assertEqual(noisy, make_scenario(1000, course, "bursts", 0.25))


if __name__ == "__main__":
    unittest.main()
