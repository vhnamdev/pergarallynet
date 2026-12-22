"""Check plan identity and waypoint states when R5 bypasses earlier items."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from .mesh_rejoin import monitor_mission
from .mission_progress import MissionIndex
from .pose_feed import TICK_NS
from .waypoint_status import WaypointStatus, mission_count_id


class WaypointStatusTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "waypoints.json"
        self.status = WaypointStatus(self.path, 5, 0)
        self.mav = Mock()

    def test_snapshot_contains_uploaded_coordinates_and_handoff_status(self):
        previous, active = MissionIndex(50, 5, 1), MissionIndex(50, 5, 3)
        self.status.observe(previous)
        self.status.request(10, self.mav)
        self.mav.mission_request_list_send.assert_called_once_with(5, 1, 0)
        self.status.receive("MISSION_COUNT", SimpleNamespace(count=5, opaque_id=50), 11, self.mav)
        for seq in range(5):
            self.status.request(11 + seq, self.mav)
            self.mav.mission_request_int_send.assert_called_with(5, 1, seq, 0)
            self.status.receive("MISSION_ITEM_INT", SimpleNamespace(
                seq=seq, command=16, frame=3, x=470000000 + seq, y=85000000, z=0.0),
                11 + seq, self.mav)
        self.mav.mission_ack_send.assert_called_once_with(5, 1, 0, 0)
        self.status.reached.add(0)
        self.status.record_handoff(previous, active, active)
        self.status.publish()
        result = json.loads(self.path.read_text())
        self.assertEqual(result["active_item"], 4)
        self.assertEqual(result["remaining_items"], 2)
        self.assertTrue(result["download_complete"])
        self.assertEqual([item["status"] for item in result["waypoints"].values()],
                         ["reached", "skipped_on_rejoin", "skipped_on_rejoin", "active", "pending"])
        self.assertEqual(result["waypoints"]["4"]["position"],
                         {"lat_deg": 47.0000003, "lon_deg": 8.5, "alt_m": 0.0})

    def test_same_count_different_plan_never_reuses_old_coordinates(self):
        self.status.observe(MissionIndex(50, 5, 1))
        self.status.request(10, self.mav)
        self.status.receive("MISSION_COUNT", SimpleNamespace(count=5, opaque_id=51), 11, self.mav)
        self.assertFalse(self.status.download_started)
        self.status.receive("MISSION_COUNT", SimpleNamespace(count=5, opaque_id=50), 11, self.mav)
        self.status.receive("MISSION_ITEM_INT", SimpleNamespace(
            seq=0, command=16, frame=3, x=470000000, y=85000000, z=0.0), 12, self.mav)
        self.status.observe(MissionIndex(51, 5, 0))
        self.status.publish()
        result = json.loads(self.path.read_text())
        self.assertEqual(result["plan_id"], 51)
        self.assertFalse(result["download_complete"])
        self.assertIsNone(result["waypoints"]["1"]["position"])
        self.status.observe(None)
        self.assertEqual(self.status.snapshot()["waypoints"], {})

    def test_reads_mavlink_count_from_old_dialect(self):
        message = Mock(spec=["get_msgbuf"])
        message.get_msgbuf.return_value = bytes((0xFD, 7, 0, 0, 0, 5, 1, 44, 0, 0,
                                                 5, 0, 254, 191, 0, 0x34, 0x12, 0, 0))
        self.assertEqual(mission_count_id(message), 0x1234)

    def test_monitor_marks_wp4_reached_and_continues_to_wp5(self):
        previous = MissionIndex(50, 5, 1)
        wp4 = MissionIndex(50, 5, 3)
        wp5 = MissionIndex(50, 5, 4)
        self.status.record_handoff(previous, wp4, wp4)
        self.status.observe(wp5)
        self.status.reached.add(wp4.seq)
        self.status.publish()
        moving = json.loads(self.path.read_text())
        self.assertEqual(moving["active_item"], 5)
        self.assertEqual(moving["remaining_items"], 1)
        self.assertEqual(moving["waypoints"]["4"]["status"], "reached")
        self.assertEqual(moving["waypoints"]["5"]["status"], "active")
        self.assertFalse(moving["mission_complete"])

        self.status.observe(wp5, complete=True)
        self.status.publish()
        finished = json.loads(self.path.read_text())
        self.assertIsNone(finished["active_item"])
        self.assertEqual(finished["remaining_items"], 0)
        self.assertEqual(finished["waypoints"]["5"]["status"], "reached")
        self.assertEqual(finished["waypoints"]["3"]["status"], "skipped_on_rejoin")
        self.assertTrue(finished["mission_complete"])

    def test_monitor_polls_until_mission_complete_without_driving(self):
        wp4, wp5 = MissionIndex(50, 5, 3), MissionIndex(50, 5, 4)
        link = Mock()
        link.waypoint_status = self.status
        readings = {10: (wp4, False), 11: (wp5, False), 12: (wp5, True)}
        link.poll.side_effect = lambda tick: self.status.observe(readings[tick][0], complete=readings[tick][1])
        link.waypoint.side_effect = lambda tick: (tick, readings[tick][0])
        log = Mock()
        with patch("perga64.mesh_rejoin.cycles", return_value=iter(((10, 0), (11, 0), (12, 0)))), \
             patch("perga64.mesh_rejoin.time_ns", return_value=10 * TICK_NS), patch("builtins.print") as terminal:
            self.assertEqual(monitor_mission(link, wp4, log), 0)
        self.assertEqual(link.poll.call_count, 3)
        link.select.assert_not_called()
        link.request_mode.assert_not_called()
        log.assert_called_once_with(12, "mission_complete", plan_id=50)
        terminal.assert_called_once_with("MISSION_COMPLETE remaining=0", flush=True)
