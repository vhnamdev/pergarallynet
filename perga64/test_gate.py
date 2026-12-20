"""Regression checks for the short projection and the fallback rule."""

import math
import unittest
from unittest.mock import PropertyMock, patch

import numpy as np

from .evaluate_gate import (
    HEADING_WEIGHT_M, LOOKAHEAD_SECONDS, checkpoint_seeds, rollout, score_commands, select_commands,
)
from .footprint import BEACON_TICKS, Footprint, FootprintObservation, FootprintWorld, Target
from .model import BilateralPolicy
from .train_stress import FEATURE_COUNT, INACTIVE, dataset_plan, world_from_row
from .simulation import DT, REUNION_RADIUS_M, Pose, WheelCommand, advance_pose
from .splits import SPLITS


class GateTests(unittest.TestCase):
    def test_projection_matches_simulator_substeps(self):
        target = (0.33, 0.62)
        candidates = ((0.4, 0.4), (-0.4, 0.5), (0.0, 0.0), (0.81, 0.66))
        actual = score_commands(np.array([candidates]), np.array([target]))[0]
        for index, command in enumerate(candidates):
            pose = Pose(0.0, 0.0, 0.0)
            for _ in range(round(LOOKAHEAD_SECONDS / DT)):
                pose, _, _ = advance_pose(pose, WheelCommand(*command))
            dx, dy = target[0] - pose.x_m, target[1] - pose.y_m
            distance = math.hypot(dx, dy)
            error = math.atan2(dy, dx) - pose.heading_rad
            self.assertAlmostEqual(actual[index], distance + HEADING_WEIGHT_M * (1 - math.cos(error)))

    def test_rule_switches_network_and_respects_teacher_margin(self):
        candidates = np.array([
            [[0.43, 0.43], [0.25, 0.25], [0.44, 0.44]],
            [[0.20, 0.20], [0.43, 0.43], [0.44, 0.44]],
            [[0.36, 0.36], [0.25, 0.25], [0.44, 0.44]],
            [[0.10, 0.10], [0.20, 0.20], [0.55, 0.55]],
            [[0.55, 0.55], [0.40, 0.40], [0.00, 0.00]],
        ])
        targets = np.array([[2.0, 0.0]] * len(candidates))
        commands, sources = select_commands(candidates, targets, np.array([True, True, True, True, False]))
        np.testing.assert_array_equal(sources, [0, 1, 2, 2, 2])
        np.testing.assert_allclose(commands[:, 0], [0.43, 0.43, 0.44, 0.55, 0.00])

    def test_rollout_keeps_neural_inputs_compatible_after_multiple_steps(self):
        example = dataset_plan("val", 1, seed=64)[0]
        models = {name: BilateralPolicy(bridge=(name == "bridge"), feature_count=FEATURE_COUNT)
                  for name in ("bridge", "control")}
        world = world_from_row(example)
        with patch("perga64.evaluate_gate.world_from_row", return_value=world):
            with patch.object(FootprintWorld, "done", new_callable=PropertyMock,
                              side_effect=lambda: world.tick >= 3):
                result = rollout(models, [example], batch_size=1)[0]
        self.assertEqual(result["steps"], 3)
        self.assertEqual(sum(result[f"{name}_steps"] for name in ("bridge", "control", "teacher")), 3)

    def test_accepts_both_checkpoint_manifest_formats(self):
        validation = list(SPLITS["val"])
        self.assertEqual(checkpoint_seeds({
            "validation_seeds": validation, "per_initialization": [{"seed": 64}]
        }), [64])
        self.assertEqual(checkpoint_seeds({"validation_seeds": validation, "model_seeds": [64]}), [64])
        with self.assertRaises(ValueError):
            checkpoint_seeds({"validation_seeds": list(SPLITS["train"]), "model_seeds": [64]})

    def test_stale_close_fallback_requires_both_conditions(self):
        example = dataset_plan("val", 1, seed=64)[0]
        models = {name: BilateralPolicy(bridge=(name == "bridge"), feature_count=FEATURE_COUNT)
                  for name in ("bridge", "control")}
        world = world_from_row(example)
        world.cache.append(Footprint(0, 0, 0))
        targets = (
            Target(REUNION_RADIUS_M, 0.0, BEACON_TICKS - 1),
            Target(REUNION_RADIUS_M + 0.01, 0.0, BEACON_TICKS),
            Target(REUNION_RADIUS_M, 0.0, BEACON_TICKS),
        )
        with (
            patch("perga64.evaluate_gate.world_from_row", return_value=world),
            patch("perga64.evaluate_gate.encode_history", return_value=INACTIVE),
            patch.object(world, "observe", return_value=FootprintObservation(None, False, 0.0)),
            patch.object(world, "relative_target", side_effect=targets),
            patch.object(FootprintWorld, "done", new_callable=PropertyMock,
                         side_effect=lambda: world.tick >= len(targets)),
            patch("perga64.evaluate_gate.select_commands", wraps=select_commands) as select,
        ):
            result = rollout(models, [example], batch_size=1, stale_close_teacher=True)[0]
        self.assertEqual([bool(call.args[2][0]) for call in select.call_args_list], [True, True, False])
        self.assertEqual(result["stale_close_teacher_steps"], 1)

    def test_zero_distance_candidate_has_finite_score(self):
        scores = score_commands(np.zeros((1, 3, 2)), np.zeros((1, 2)))
        np.testing.assert_array_equal(scores, np.zeros((1, 3)))


if __name__ == "__main__":
    unittest.main()
