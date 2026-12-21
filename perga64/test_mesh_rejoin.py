"""Check the terminal protocol's clock, frame, and publisher lease handling."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from .footprint import Footprint
from .mesh_rejoin import PUBLISH_LEASE_TICKS, run_source
from .pose_feed import POSE_MAX_AGE_TICKS, PoseReading, read_pose
from .rejoin_handshake import PositionBeacon, RejoinRequest, Session, SourceKeepalive
from .rejoin_udp import decode, encode
from .simulation import Pose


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
