"""Ensure field metrics use age-bounded pose data and independent run logs."""

import unittest

from .score_field_trial import score


def event(tick, name, **fields):
    return {"tick": tick, "event": name, **fields}


def samples(ticks, x):
    return [event(tick, "pose_sample", measurement_tick=tick, x_m=x, y_m=0.0) for tick in ticks]


class FieldTrialScoreTests(unittest.TestCase):
    def setUp(self):
        self.follower_header = event(100, "terminal_started", vehicle="ugv-5", role="preview",
                                     frame_id="field", run_id=5, method="pergarallynet", seed=7)
        self.fx = [self.follower_header, event(101, "source_selected", source="ugv-3"),
                   event(101, "ack_accepted", source="ugv-3"),
                   event(102, "beacon_accepted", source="ugv-3", x_m=0.0, y_m=0.0),
                   event(102, "preview_started", source="ugv-3"), *samples(range(101, 111), 0.0),
                   event(110, "terminal_stopped")]
        self.source_header = event(95, "terminal_started", vehicle="ugv-3", role="source",
                                   frame_id="field", run_id=5)
        self.px4 = [event(100, "bridge_started", run_id=5),
                    event(102, "setpoint", run_id=5, offboard=True, forward_mps=0.2, yaw_ned_rad_s=0.0),
                    event(110, "setpoint", run_id=5, offboard=True, forward_mps=0.0, yaw_ned_rad_s=0.0)]
        self.settings = dict(radius_m=1.0, dwell_ticks=3, horizon_ticks=10, max_gap_ticks=2)

    def test_reunion_requires_sustained_pairing_and_ignores_beacon_positions(self):
        source = [self.source_header, *samples(range(101, 104), 6.0),
                  *samples(range(104, 110), 0.5), *samples([110], 0.2)]
        result = score(self.fx, [source], self.px4, **self.settings)
        self.assertEqual(result["status"], "rejoined")
        self.assertEqual(result["terminal_to_first_ack_s"], 0.1)
        self.assertEqual(result["terminal_to_reunion_s"], 0.7)
        self.assertEqual(result["motion_setpoint_to_reunion_s"], 0.5)
        self.assertEqual(result["min_separation_m"], 0.2)
        self.assertEqual(result["pose_pair_coverage"], 1.0)

    def test_handoff_resets_dwell_and_missing_window_is_indeterminate(self):
        follower = sorted([*self.fx, event(104, "source_lost", source="ugv-3"),
                           event(104, "source_selected", source="ugv-1"),
                           event(105, "preview_started", source="ugv-1")], key=lambda row: row["tick"])
        first = [self.source_header, *samples(range(101, 104), 0.0)]
        next_source = [{**self.source_header, "vehicle": "ugv-1"}, *samples([105, 106, 110], 0.0)]
        result = score(follower, [first, next_source], self.px4, **self.settings)
        self.assertEqual(result["status"], "indeterminate")
        self.assertEqual(result["failovers"], [{"former": "ugv-3", "next": "ugv-1", "resume_s": 0.1}])
        self.assertLess(result["pose_pair_coverage"], 1.0)

    def test_ackermann_zero_setpoint_does_not_count_as_motion(self):
        log = [self.px4[0],
               event(102, "setpoint", run_id=5, mode_active=True, forward_mps=0.0, steering_normalized=0.0),
               event(103, "setpoint", run_id=5, mode_active=True, forward_mps=0.2, steering_normalized=-0.5)]
        result = score(self.fx, [], log, **self.settings)
        self.assertEqual(result["terminal_to_first_motion_setpoint_s"], 0.3)

    def test_preview_only_and_run_id_mismatch(self):
        self.assertEqual(score(self.fx, [], None, **self.settings)["status"], "preview_only")
        with self.assertRaises(ValueError):
            score(self.fx, [[{**self.source_header, "run_id": 7}]], self.px4, **self.settings)
        with self.assertRaises(ValueError):
            score(self.fx, [], [{**self.px4[0], "run_id": 7}], **self.settings)

    def test_complete_observation_without_reunion_times_out(self):
        source = [self.source_header, *samples([101, 103, 105, 107, 109, 110], 5.0)]
        result = score(self.fx, [source], self.px4, **self.settings)
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["pose_pair_coverage"], 1.0)
