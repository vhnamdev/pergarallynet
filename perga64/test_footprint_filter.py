"""Checks for causal denoising before the existing acceleration predictor."""

import unittest

import torch

from .evaluate_gate import rollout as gate_rollout
from .evaluate_intercept import feature_axes, rollout
from .evaluate_stress import COURSES, make_scenario
from .footprint import Footprint
from .footprint_filter import smooth_footprints
from .model import BilateralPolicy
from .train_stress import FEATURE_COUNT


class FootprintFilterTests(unittest.TestCase):
    def test_straight_line_is_preserved_with_irregular_beacons(self):
        marks = [Footprint(tick, 0.02 * tick, -0.01 * tick) for tick in (0, 50, 150, 250)]
        filtered = smooth_footprints(marks)
        for expected, actual in zip(marks[-3:], filtered, strict=True):
            self.assertEqual(actual.tick, expected.tick)
            self.assertAlmostEqual(actual.x_m, expected.x_m)
            self.assertAlmostEqual(actual.y_m, expected.y_m)

    def test_smoothing_reduces_apparent_acceleration_from_noisy_middle_mark(self):
        marks = (Footprint(0, 0.0, 0.0), Footprint(50, 1.15, 0.45), Footprint(100, 2.3, 0.0))
        filtered = smooth_footprints(marks)
        self.assertLess(abs(feature_axes(filtered)[1][2]), abs(feature_axes(marks)[1][2]))
        self.assertEqual(marks[1].y_m, 0.45)

    def test_filtered_teacher_matches_gate_when_only_teacher_is_selected(self):
        torch.set_num_threads(1)
        course = next(course for course in COURSES if course.name == "turn_90_mid")
        seed = 1000
        scenario = make_scenario(seed, course, "bursts", 0.25)
        teacher = rollout(scenario, "constant_acceleration", filter_footprints=True)
        models = {name: BilateralPolicy(bridge=(name == "bridge"), feature_count=FEATURE_COUNT).eval()
                  for name in ("bridge", "control")}
        row = {"course": course.name, "channel": "bursts", "noise_std_m": 0.25, "seed": seed}
        gate = gate_rollout(models, [row], batch_size=1, teacher_margin_m=-1000.0,
                            filter_footprints=True)[0]
        self.assertEqual(gate["teacher_steps"], gate["steps"])
        self.assertEqual(gate["reunited"], teacher["reunited"])
        self.assertEqual(gate["seconds"], teacher["seconds"])
        self.assertAlmostEqual(gate["closest_m"], teacher["closest_m"], places=5)

    def test_one_or_two_marks_use_the_existing_fallback(self):
        marks = (Footprint(0, 0.0, 0.0), Footprint(100, 1.0, 0.5))
        self.assertEqual(smooth_footprints(()), ())
        self.assertEqual(smooth_footprints(marks[:1]), marks[:1])
        self.assertEqual(smooth_footprints(marks), marks)


if __name__ == "__main__":
    unittest.main()
