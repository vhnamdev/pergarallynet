"""Regression tests for the experimental controls and the simulated environment."""

from dataclasses import replace
import unittest

from .simulation import (
    CALL_TICKS,
    DT,
    EPISODE_TICKS,
    MAX_WHEEL_SPEED_MPS,
    Pose,
    REPLY_DELAY_TICKS,
    REUNION_RADIUS_M,
    Scenario,
    Simulator,
    WheelCommand,
)
from .splits import SPLITS


class SimulationTests(unittest.TestCase):
    def test_frozen_episode_splits_are_disjoint(self):
        self.assertEqual(SPLITS, {
            "train": range(0, 128),
            "val": range(1000, 1024),
            "test": range(2000, 2100),
        })
        seeds = [seed for split in SPLITS.values() for seed in split]
        self.assertEqual(len(seeds), len(set(seeds)))

    def test_initial_reply_and_outages_follow_contract(self):
        for seed in SPLITS["train"]:
            with self.subTest(seed=seed):
                scenario = Scenario.from_seed(seed)
                self.assertEqual(scenario, Scenario.from_seed(seed))
                self.assertIsNotNone(scenario.bearing_noise_by_tick[REPLY_DELAY_TICKS])
                previous_end = 0
                for outage in scenario.outages:
                    self.assertIn(outage.start_tick - previous_end, range(30, 61))
                    self.assertIn(outage.end_tick - outage.start_tick, range(20, 51))
                    previous_end = outage.end_tick

                for tick, noise in enumerate(scenario.bearing_noise_by_tick):
                    scheduled = (tick >= REPLY_DELAY_TICKS
                                 and (tick - REPLY_DELAY_TICKS) % CALL_TICKS == 0)
                    blocked = any(outage.contains(tick) for outage in scenario.outages)
                    self.assertEqual(noise is not None, scheduled and not blocked)

    def test_signal_availability_does_not_depend_on_trajectory(self):
        scenario = Scenario.from_seed(0)
        stationary = Simulator(scenario)
        rotating = Simulator(scenario)
        while not stationary.done:
            self.assertEqual(stationary.observe().has_reply, rotating.observe().has_reply)
            stationary.step(WheelCommand(0.0, 0.0))
            rotating.step(WheelCommand(-0.3, 0.3))
        self.assertEqual(stationary.tick, EPISODE_TICKS)
        self.assertFalse(stationary.reunited)
        self.assertNotEqual(stationary.pose.heading_rad, rotating.pose.heading_rad)
        with self.assertRaises(RuntimeError):
            stationary.observe()

    def test_zero_bearing_is_a_received_signal(self):
        source = Scenario.from_seed(0)
        noise = (0.0,) + source.bearing_noise_by_tick[1:]
        simulator = Simulator(replace(source, initial_pose=Pose(-5.0, 0.0, 0.0),
                                      bearing_noise_by_tick=noise))
        self.assertTrue(simulator.observe().has_reply)
        self.assertEqual(simulator.observe().bearing_rad, 0.0)

    def test_motion_limits_and_reunion(self):
        source = Scenario.from_seed(0)
        simulator = Simulator(replace(source, initial_pose=Pose(-0.48, 0.0, 0.0)))
        with self.assertRaises(ValueError):
            simulator.step(WheelCommand(float("nan"), 0.0))
        self.assertEqual(simulator.tick, 0)
        command = simulator.step(WheelCommand(3.0, 3.0))
        self.assertEqual(command, WheelCommand(MAX_WHEEL_SPEED_MPS, MAX_WHEEL_SPEED_MPS))
        self.assertAlmostEqual(simulator.distance_m, 0.48 - MAX_WHEEL_SPEED_MPS * DT)
        self.assertLess(simulator.distance_m, REUNION_RADIUS_M)
        self.assertTrue(simulator.done)
        self.assertTrue(simulator.reunited)
        with self.assertRaises(RuntimeError):
            simulator.step(command)


if __name__ == "__main__":
    unittest.main()
