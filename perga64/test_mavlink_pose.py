"""Check pose pairing, coordinate conversion and timestamp invalidation."""

import unittest
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from .mavlink_pose import MAX_POSE_AGE_NS, EnuFrame, PoseDecoder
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
