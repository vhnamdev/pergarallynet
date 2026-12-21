"""Check pose pairing, coordinate conversion and timestamp invalidation."""

import unittest
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from .mavlink_pose import MAX_POSE_AGE_NS, EnuFrame, PoseDecoder, check_stream, publish
from .pose_feed import TICK_NS, read_pose, write_snapshot


NOW = 1_790_000_000_000_000_000


def message(kind, system=5, **fields):
    return SimpleNamespace(get_type=lambda: kind, get_srcSystem=lambda: system,
                           get_srcComponent=lambda: 1, **fields)


class MavlinkPoseTests(unittest.TestCase):
    def setUp(self):
        self.frame = EnuFrame.from_degrees(0.0, 0.0)
        self.decoder = PoseDecoder(self.frame, 5)

    def populate(self):
        for packet in (
            message("SYSTEM_TIME", time_boot_ms=1_000, time_unix_usec=NOW // 1_000),
            message("GPS_RAW_INT", fix_type=3),
            message("GLOBAL_POSITION_INT", time_boot_ms=980, lat=100, lon=100),
            message("ATTITUDE", time_boot_ms=1_000, yaw=0.0, yawspeed=0.25),
        ):
            self.decoder.ingest(packet, NOW)

    def test_shared_coordinates_and_timestamp_use_oldest_measurement(self):
        self.populate()
        snapshot = self.decoder.snapshot(NOW)
        self.assertEqual(snapshot["tick"], (NOW - 20_000_000) // TICK_NS)
        self.assertAlmostEqual(snapshot["x_m"], 1.1131949, places=6)
        self.assertAlmostEqual(snapshot["y_m"], 1.1057428, places=6)
        self.assertAlmostEqual(snapshot["heading_rad"], pi / 2)
        self.assertEqual(snapshot["yaw_rate_rad_s"], -0.25)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "pose.json"
            write_snapshot(path, snapshot)
            reading = read_pose(path, self.frame.frame_id, NOW // TICK_NS)
            self.assertAlmostEqual(reading.pose.x_m, snapshot["x_m"])
            write_snapshot(path, {**snapshot, "valid": False})
            self.assertIsNone(read_pose(path, self.frame.frame_id, NOW // TICK_NS))

    def test_stale_unpaired_or_lost_fix_does_not_produce_pose(self):
        self.populate()
        self.assertIsNone(self.decoder.snapshot(NOW + MAX_POSE_AGE_NS))
        self.decoder.ingest(message("GPS_RAW_INT", system=4, fix_type=0), NOW)
        self.assertIsNotNone(self.decoder.snapshot(NOW))
        self.decoder.ingest(message("ATTITUDE", time_boot_ms=1_200, yaw=0.0, yawspeed=0), NOW)
        self.assertIsNone(self.decoder.snapshot(NOW + 200_000_000))
        self.decoder.ingest(message("GLOBAL_POSITION_INT", time_boot_ms=1_200, lat=100, lon=100), NOW)
        self.assertIsNotNone(self.decoder.snapshot(NOW + 200_000_000))
        self.decoder.ingest(message("GPS_RAW_INT", fix_type=2), NOW + 200_000_000)
        self.assertIsNone(self.decoder.snapshot(NOW + 200_000_000))

    def test_reboot_and_invalid_utc_drop_cached_samples(self):
        self.populate()
        self.decoder.ingest(message("SYSTEM_TIME", time_boot_ms=10, time_unix_usec=0), NOW)
        self.assertIsNone(self.decoder.snapshot(NOW))
        self.decoder.ingest(message("SYSTEM_TIME", time_boot_ms=20, time_unix_usec=NOW // 1_000), NOW)
        self.assertIsNone(self.decoder.snapshot(NOW))
        self.decoder.ingest(message("GPS_RAW_INT", fix_type=3), NOW)
        self.decoder.ingest(message("GLOBAL_POSITION_INT", time_boot_ms=20, lat=0, lon=0), NOW)
        self.decoder.ingest(message("ATTITUDE", time_boot_ms=20, yaw=pi / 2, yawspeed=0), NOW)
        self.assertAlmostEqual(self.decoder.snapshot(NOW)["heading_rad"], 0)

    def test_pose_feed_retains_fresh_pair_across_transient_mismatch_but_not_fix_loss(self):
        self.populate()
        pose = self.decoder.snapshot(NOW)
        connection = Mock()
        connection.recv_match.side_effect = [
            None,
            message("ATTITUDE", time_boot_ms=1_200, yaw=0.0, yawspeed=0.0),
            message("GPS_RAW_INT", fix_type=1),
        ]
        with (
            patch("perga64.mavlink_pose.monotonic", side_effect=[0.0, 0.1, 0.2, 0.3, 0.5]),
            patch("perga64.mavlink_pose.time_ns", side_effect=[NOW, NOW + TICK_NS, NOW + 2 * TICK_NS]),
            patch("perga64.mavlink_pose.write_snapshot") as write,
        ):
            publish(connection, self.decoder, Path("pose.json"), 0.4)
        invalid = {"frame_id": self.frame.frame_id, "valid": False}
        self.assertEqual([call.args[1] for call in write.call_args_list], [invalid, pose, invalid, invalid])

    def test_stream_check_reports_missing_clock_separately_from_wrong_endpoint(self):
        packets = [
            message("SYSTEM_TIME", system=4, time_boot_ms=1_000, time_unix_usec=NOW // 1_000),
            message("GPS_RAW_INT", fix_type=3),
            message("GLOBAL_POSITION_INT", time_boot_ms=1_000, lat=0, lon=0),
            message("ATTITUDE", time_boot_ms=1_000, yaw=0.0, yawspeed=0.25),
        ]
        with patch("perga64.mavlink_pose.telemetry", return_value=[(packet, NOW) for packet in packets]):
            result = check_stream(Mock(), self.decoder, 2.0)
        self.assertEqual(result["missing_messages"], ["SYSTEM_TIME"])
        self.assertEqual(result["ignored_other_endpoints"], 1)
        self.assertEqual(result["valid_pose_ticks"], 0)
        self.assertFalse(result["valid_at_end"])
