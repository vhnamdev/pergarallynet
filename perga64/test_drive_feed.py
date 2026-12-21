"""Check experimental R5 command expiration and differential-drive mapping."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .drive_feed import COMMAND_MAX_AGE_TICKS, DriveIntent, read_intent, write_intent
from .footprint import Footprint
from .pose_feed import POSE_MAX_AGE_TICKS, PoseReading
from .px4_rover import STOP, RoverLimits
from .rejoin_election import SOURCE_TIMEOUT_TICKS
from .simulation import Pose, WheelCommand


class DriveFeedTests(unittest.TestCase):
    def test_current_command_is_bound_to_run_and_expires(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "control.json"
            pose = PoseReading(10, Pose(0, 0, 0), 0)
            write_intent(path, 10, 1, WheelCommand(0.1, 0.2), pose=pose, mark=Footprint(8, 3, 4))
            result = read_intent(path, 10, 1)
            self.assertEqual(result.wheels, WheelCommand(0.1, 0.2))
            self.assertEqual(result.separation_m, 5)
            self.assertAlmostEqual(result.source_age_s, 0.3)
            self.assertIsNone(read_intent(path, 10, 2))
            self.assertIsNone(read_intent(path, 9, 1))
            self.assertIsNone(read_intent(path, 10 + COMMAND_MAX_AGE_TICKS + 1, 1))
            write_intent(path, 10, 1, WheelCommand(1.0, 1.0), pose=pose, mark=Footprint(8, 3, 4))
            self.assertIsNone(read_intent(path, 10, 1))
            write_intent(path, 11, 1, session_open=False)
            self.assertIsNone(read_intent(path, 11, 1))

    def test_recent_command_with_stale_measurement_yields_hold(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "control.json"
            tick = SOURCE_TIMEOUT_TICKS + POSE_MAX_AGE_TICKS + 10
            wheels = WheelCommand(0.1, 0.2)
            valid = PoseReading(tick, Pose(0, 0, 0), 0)
            old = PoseReading(tick - POSE_MAX_AGE_TICKS - 1, Pose(0, 0, 0), 0)
            stale_cases = ((old, Footprint(tick - 1, 6, 0)),
                           (valid, Footprint(tick - SOURCE_TIMEOUT_TICKS, 6, 0)))
            for pose, mark in stale_cases:
                write_intent(path, tick, 1, wheels, pose=pose, mark=mark)
                hold = read_intent(path, tick, 1)
                self.assertFalse(hold.pursuing)
                self.assertEqual(hold.wheels, WheelCommand(0, 0))

    def test_enu_turn_sign_and_speed_limits(self):
        limits = RoverLimits(0.4, 0.3, 1.0, 1.0, 0.5, 0.5)
        forward, yaw_ned = limits.setpoint(DriveIntent(WheelCommand(0.2, 0.4), 10, 0.1))
        self.assertAlmostEqual(forward, 0.225)
        self.assertAlmostEqual(yaw_ned, -0.375)
        forward, yaw_ned = limits.setpoint(DriveIntent(WheelCommand(0.25, -0.25), 10, 0.1))
        self.assertAlmostEqual(forward, 0.0)
        self.assertAlmostEqual(yaw_ned, 1.0)

    def test_standoff_accounts_for_age_and_position_error(self):
        limits = RoverLimits(0.4, 0.3, 1.0, 1.0, 0.5, 0.5)
        wheels = WheelCommand(0.2, 0.2)
        self.assertEqual(limits.setpoint(DriveIntent(wheels, 2.0, 1.0)), STOP)
        self.assertEqual(limits.setpoint(DriveIntent(wheels, 2.1, 1.0)), (0.2, 0.0))
