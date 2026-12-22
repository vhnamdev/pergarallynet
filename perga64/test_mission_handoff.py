"""Validate mission handoff ordering and reject mismatched or stale progress."""

import unittest

from .footprint import Footprint
from .mission_handoff import MissionHandoff
from .mission_progress import HOLD, MISSION, MissionIndex, px4_plan_id
from .pose_feed import PoseReading
from .rejoin_handshake import MissionProgress, Session
from .rejoin_udp import decode, encode
from .simulation import Pose


class LocalMission:
    def __init__(self):
        self.mode = (4, 11)
        self.current = (0, MissionIndex(50, 4, 1))
        self.commands = []

    def waypoint(self, _):
        return self.current

    def armed_mode(self, _):
        return self.mode

    def select(self, seq):
        self.commands.append(("waypoint", seq))
        self.current = None

    def request_mode(self, mode):
        self.commands.append(("mode", mode))


class MissionHandoffTests(unittest.TestCase):
    session = Session("ugv-5", "ugv-3", 90)

    def setUp(self):
        self.link = LocalMission()
        self.handoff = MissionHandoff(self.link, 1.5, 5)

    def progress(self, tick, plan_id=50, seq=3):
        return MissionProgress(self.session, Footprint(tick, 0.2, 0), "field", MissionIndex(plan_id, 4, seq))

    def pose(self, tick):
        return PoseReading(tick, Pose(0, 0, 0), 0)

    def test_legacy_pymavlink_reads_trimmed_plan_id_extension(self):
        class OldDialect:
            def get_msgbuf(self):
                return bytes((0xFD, 8, 0, 0, 0, 3, 1, 42, 0, 0, 3, 0, 4, 0, 3, 1, 0x34, 0x12, 0, 0))

        self.assertEqual(px4_plan_id(OldDialect()), 0x1234)

    def test_wire_roundtrip_and_validation(self):
        packet = self.progress(1)
        self.assertEqual(decode(encode(packet)), packet)
        with self.assertRaises(ValueError):
            decode(encode(packet).replace(b',50,4,3]', b',50,4,4]'))

    def test_handoff_waits_for_hold_adapter_release_and_waypoint_readback(self):
        self.assertFalse(self.handoff.observe(10, self.progress(10), self.pose(10)))
        self.assertTrue(self.handoff.observe(15, self.progress(15), self.pose(15)))
        self.handoff.advance(16, self.progress(16), True)
        self.link.mode = HOLD
        self.handoff.advance(17, self.progress(17), False)
        self.assertEqual(self.link.commands, [])
        self.handoff.advance(18, self.progress(18), True)
        self.assertEqual(self.link.commands, [("waypoint", 3)])
        self.link.current = (18, MissionIndex(50, 4, 3))
        self.handoff.advance(19, self.progress(19), True)
        self.assertEqual(self.link.commands, [("waypoint", 3)])
        self.link.current = (20, MissionIndex(50, 4, 3))
        self.handoff.advance(20, self.progress(20), True)
        self.assertEqual(self.link.commands[-1], ("mode", MISSION))
        self.link.mode = MISSION
        self.assertEqual(self.handoff.advance(21, self.progress(21), True), "mission_resumed")

    def test_stale_wrong_plan_or_backwards_waypoint_cannot_trigger(self):
        for t in range(10, 30):
            for packet in (self.progress(t, plan_id=51), self.progress(t, seq=0), self.progress(1)):
                self.assertFalse(self.handoff.observe(t, packet, self.pose(t)))
        self.assertEqual(self.link.commands, [])

    def test_source_can_advance_from_wp4_to_wp5_during_handoff(self):
        def progress(tick, seq):
            return MissionProgress(self.session, Footprint(tick, 0.2, 0), "field", MissionIndex(50, 5, seq))

        self.link.current = (10, MissionIndex(50, 5, 1))
        self.assertFalse(self.handoff.observe(10, progress(10, 3), self.pose(10)))
        self.assertTrue(self.handoff.observe(15, progress(15, 3), self.pose(15)))
        self.link.mode = HOLD
        self.handoff.advance(16, progress(16, 3), True)
        self.link.current = (17, MissionIndex(50, 5, 3))
        self.handoff.advance(18, progress(18, 4), True)
        self.assertEqual(self.link.commands, [("waypoint", 3), ("waypoint", 4)])
        self.link.current = (19, MissionIndex(50, 5, 4))
        self.handoff.advance(19, progress(19, 4), True)
        self.link.mode = MISSION
        self.assertEqual(self.handoff.advance(20, progress(20, 4), True), "mission_resumed")
        self.assertEqual(self.handoff.previous.seq, 1)
        self.assertEqual(self.handoff.resume_current.count - self.handoff.resume_current.seq, 1)

    def test_accepts_same_plan_if_r5_advances_before_mission_readback(self):
        def progress(tick):
            return MissionProgress(self.session, Footprint(tick, 0.2, 0), "field", MissionIndex(50, 5, 3))

        self.link.current = (10, MissionIndex(50, 5, 1))
        self.handoff.observe(10, progress(10), self.pose(10))
        self.assertTrue(self.handoff.observe(15, progress(15), self.pose(15)))
        self.link.mode = HOLD
        self.handoff.advance(16, progress(16), True)
        self.link.current = (17, MissionIndex(50, 5, 3))
        self.handoff.advance(17, progress(17), True)
        self.link.mode = MISSION
        self.link.current = (18, MissionIndex(50, 5, 4))
        self.assertEqual(self.handoff.advance(18, progress(18), True), "mission_resumed")
        self.assertEqual(self.handoff.target.seq, 3)
        self.assertEqual(self.handoff.resume_current.seq, 4)
