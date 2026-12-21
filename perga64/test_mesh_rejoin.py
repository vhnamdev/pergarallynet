"""Check the terminal protocol's clock, frame, and publisher lease handling."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from .footprint import Footprint
from .mesh_rejoin import PUBLISH_LEASE_TICKS, run_follower, run_source
from .pose_feed import POSE_MAX_AGE_TICKS, PoseReading, read_pose
from .rejoin_election import SourceOffer, SourceProbe
from .rejoin_handshake import PositionBeacon, RejoinAck, RejoinRequest, Session, SourceKeepalive
from .rejoin_udp import decode, encode
from .simulation import Pose, WheelCommand


class MeshRejoinTests(unittest.TestCase):
    def test_pose_snapshot_requires_matching_frame_and_current_clock(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "pose.json"
            reading = dict(frame_id="test", tick=7, x_m=1, y_m=2, heading_rad=0, yaw_rate_rad_s=0)
            path.write_text(json.dumps(reading))
            self.assertEqual(read_pose(path, "test", 7), PoseReading(7, Pose(1, 2, 0), 0))
            self.assertIsNone(read_pose(path, "another-frame", 7))
            self.assertIsNone(read_pose(path, "test", 6))
            self.assertIsNone(read_pose(path, "test", 7 + POSE_MAX_AGE_TICKS + 1))

    def test_framed_beacon_and_keepalive_roundtrip(self):
        session = Session("ugv-5", "ugv-1", 10**18)
        for packet in (
            PositionBeacon(session, Footprint(5, 1.5, 2.5), "bench-enu"),
            SourceKeepalive(session),
        ):
            self.assertEqual(decode(encode(packet)), packet)

    def test_expired_publisher_ignores_old_keepalive_and_accepts_new_request(self):
        old = Session("ugv-5", "ugv-1", 1)
        new = Session("ugv-5", "ugv-1", 2)
        expired = PUBLISH_LEASE_TICKS + 1
        clock = [(1, 0), (expired, 0), (expired + 1, 0)]
        messages = [[RejoinRequest(old)], [SourceKeepalive(old)], [RejoinRequest(new)]]
        peer = Mock()
        log = Mock()
        with (
            patch("perga64.mesh_rejoin.cycles", return_value=clock),
            patch("perga64.mesh_rejoin.receive_window", side_effect=messages),
            patch("perga64.mesh_rejoin.read_pose", return_value=PoseReading(1, Pose(2, 0, 0), 0)),
        ):
            run_source(peer, {"ugv-5": ("127.0.0.1", 10005)}, "ugv-1", Path("unused"), "bench", None, log)
        beacons = [call.args[0] for call in peer.send.call_args_list if isinstance(call.args[0], PositionBeacon)]
        self.assertEqual([packet.session for packet in beacons], [old, new])
        log.assert_any_call(expired, "publisher_lease_expired", request_id=old.request_id)

    def test_future_beacon_one_tick_ahead_is_used_at_its_stamp(self):
        probe = SourceProbe("ugv-5", 41)
        session = Session("ugv-5", "ugv-1", 41)
        beacon = PositionBeacon(session, Footprint(5, 2, 0), "bench")
        out_of_window = PositionBeacon(session, Footprint(6, 5, 0), "bench")
        controller = Mock(cache=())
        controller.step.return_value = Mock(command=WheelCommand(0.1, 0.1), source="bridge")
        log = Mock()
        roster = {f"ugv-{n}": ("127.0.0.1", 10_000 + n) for n in range(1, 6)}
        with (
            patch("perga64.mesh_rejoin.time_ns", return_value=41),
            patch("perga64.mesh_rejoin.cycles", return_value=[(tick, 0) for tick in range(6)]),
            patch("perga64.mesh_rejoin.receive_window", side_effect=[
                [SourceOffer(probe, "ugv-1")], [], [], [], [RejoinAck(session), beacon, beacon, out_of_window], [],
            ]),
            patch("perga64.mesh_rejoin.read_pose", return_value=PoseReading(3, Pose(0, 0, 0), 0)),
        ):
            run_follower(Mock(), roster, Path("unused"), "bench", None, 7, controller, log)
        controller.step.assert_called_once_with(5, Pose(0, 0, 0), 0, [beacon.footprint])
        log.assert_any_call(4, "beacon_waiting_for_tick", source="ugv-1", measurement_tick=5)
        log.assert_any_call(4, "invalid_beacon", source="ugv-1", measurement_tick=6, x_m=5, y_m=0)
