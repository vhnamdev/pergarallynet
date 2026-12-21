"""Replay the original closed-loop controller using sensor data alone."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import baselines, evaluate_gate, evaluate_realism, learned_forecast
from .footprint import Footprint, MAX_AGE_TICKS
from .rejoin_runtime import KalmanRejoinController, RejoinController
from .simulation import Pose, WheelCommand
from .splits import SPLITS


RUNS = Path(__file__).parent / "runs" / "final-10init"
POLICIES = RUNS / "policy-seed-1"
FORECASTER = RUNS / "forecaster-seed-1" / "forecaster.pt"


class RejoinRuntimeTests(unittest.TestCase):
    def test_kf_cv_runtime_matches_locked_baseline_on_validation(self):
        examples = evaluate_realism.rows_for([SPLITS["val"].start])
        example = next(row for row in examples if row["course"] == "s_curve" and row["noise_std_m"] == 0.25)
        world = evaluate_realism.world(example, 9, "all")
        controller = KalmanRejoinController()
        original_step = world.step
        previous = set()
        origin_heading = world.scenario.initial_pose.heading_rad

        def compare_step(command):
            nonlocal previous
            local_pose = Pose(*world.odometry_position(world.pose.x_m, world.pose.y_m),
                              world.pose.heading_rad - origin_heading)
            beacons = [mark for mark in world.cache if mark.tick not in previous]
            previous = {mark.tick for mark in world.cache}
            decision = controller.step(world.tick, local_pose, world.yaw_rate_rad_s, beacons)
            applied = original_step(command)
            self.assertEqual(decision.source, "kf_cv")
            np.testing.assert_allclose(
                (decision.command.left_mps, decision.command.right_mps),
                (applied.left_mps, applied.right_mps), atol=1e-9, rtol=0,
            )
            return applied

        with patch.object(world, "step", side_effect=compare_step):
            baselines.rollout(world.scenario, "kf_cv", baselines.POLICY_PARAMS["kf_cv"], world=world)
        self.assertGreater(world.tick, 50)

    def test_replays_locked_controller_tick_by_tick_on_validation(self):
        seed = SPLITS["val"].start
        rows = evaluate_realism.rows_for([seed])
        for factor, course, start_offset, noise in (
            ("ideal", "straight", 3, 0.0),
            ("all", "s_curve", 9, 0.25),
        ):
            with self.subTest(factor=factor, course=course):
                row = next(r for r in rows if r["course"] == course and r["noise_std_m"] == noise)
                self._compare_trace(row, factor, start_offset)

    def _compare_trace(self, row, factor, start_offset):
        world = evaluate_realism.world(row, start_offset, factor)
        origin_heading = world.scenario.initial_pose.heading_rad
        inputs = []
        selections = []
        observe = world.observe
        select = evaluate_gate.select_commands

        def capture_observation():
            previous = {mark.tick for mark in world.cache}
            obs = observe()
            position = world.odometry_position(world.pose.x_m, world.pose.y_m)
            local_pose = Pose(*position, world.pose.heading_rad - origin_heading)
            arrived = tuple(mark for mark in world.cache if mark.tick not in previous)
            inputs.append((world.tick, local_pose, obs.yaw_rate_rad_s, arrived))
            return obs

        def capture_selection(candidates, target, allow_network, **kwargs):
            commands, sources = select(candidates, target, allow_network, **kwargs)
            selections.append((commands[0], evaluate_gate.SOURCES[sources[0]], target[0]))
            return commands, sources

        with (
            patch.dict(os.environ, {"PERGA_RKF_LEAD": "gated", "PERGA_RKF_FEAT": "kf_cv",
                                    "PERGA_FORECASTER": str(FORECASTER), "PERGA_GATE_NIS": "9.21",
                                    "PERGA_GATE_GAP_S": "1000"}),
            patch.object(learned_forecast, "_MODEL", None, create=True),
            patch.object(evaluate_realism, "world", return_value=world),
            patch.object(world, "observe", side_effect=capture_observation),
            patch.object(evaluate_gate, "select_commands", side_effect=capture_selection),
        ):
            result, = evaluate_realism.hybrid_new([row], start_offset, factor, POLICIES, "replay")

        self.assertEqual(len(inputs), result["steps"])
        self.assertGreater(len(inputs), 50)
        self.assertGreater(result["bridge_steps"] + result["control_steps"], 0)
        controller = RejoinController(POLICIES, FORECASTER)
        for frame, (command, source, target) in zip(inputs, selections, strict=True):
            decision = controller.step(*frame)
            self.assertEqual(decision.source, source, f"tick {frame[0]}")
            np.testing.assert_allclose(
                (decision.command.left_mps, decision.command.right_mps), command,
                rtol=0, atol=1e-7, err_msg=f"wheel commands at tick {frame[0]}",
            )
            intercept = decision.intercept
            np.testing.assert_allclose(
                (intercept.forward_m, intercept.left_m) if intercept else (0.0, 0.0),
                target, rtol=0, atol=1e-9, err_msg=f"intercept at tick {frame[0]}",
            )

    def test_orders_delayed_footprints_drops_duplicates_and_expires_cache(self):
        controller = RejoinController(POLICIES, FORECASTER)
        pose = Pose(0.0, 0.0, 0.0)
        empty = controller.step(49, pose, 0.0)
        self.assertEqual(empty.command, WheelCommand(0.0, 0.0))
        self.assertEqual(empty.source, "teacher")
        newest = Footprint(50, 4.0, 0.0)
        older = Footprint(0, 2.0, 0.0)
        controller.step(50, pose, 0.0, [newest])
        with self.assertRaises(ValueError):
            controller.step(51, pose, 0.0, [Footprint(52, 0.0, 0.0)])
        controller.step(51, pose, 0.0, [Footprint(50, 99.0, 99.0), older])
        self.assertEqual(controller.cache, (older, newest))
        for tick in range(52, newest.tick + MAX_AGE_TICKS + 1):
            decision = controller.step(tick, pose, 0.0)
        self.assertEqual(controller.cache, ())
        self.assertIsNone(decision.intercept)
        self.assertEqual(decision.command, WheelCommand(0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
