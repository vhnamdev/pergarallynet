"""Exercise discovery, packet faults, and their effects on the real controller."""

import unittest

import torch

from .footprint import BEACON_TICKS, MAX_AGE_TICKS, Footprint
from .rejoin_handshake import BeaconSource, PositionBeacon, RejoinAck, RejoinReceiver, RejoinRequest, Session
from .rejoin_runtime import RejoinController
from .simulate_rejoin_handshake import FAULTS, RUNS, simulate
from .simulation import REUNION_RADIUS_M


class HandshakeTests(unittest.TestCase):
    def setUp(self):
        self.session = Session("ugv-5", "ugv-4", 1)

    def test_retry_resends_cached_beacon_without_restarting_the_schedule(self):
        source = BeaconSource("ugv-4")
        request = RejoinRequest(self.session)
        self.assertEqual(source.on_request(request, 0), (RejoinAck(self.session),))
        first = source.sample(0, 2.0, 3.0)
        self.assertIsNotNone(first)
        self.assertEqual(source.on_request(request, 10), (RejoinAck(self.session), first))
        self.assertIsNone(source.sample(BEACON_TICKS - 1, 2.0, 3.0))
        self.assertEqual(source.sample(BEACON_TICKS, 3.0, 3.0).footprint.tick, BEACON_TICKS)

    def test_only_current_session_and_valid_measurements_are_accepted(self):
        receiver = RejoinReceiver(self.session)
        wrong = Session("ugv-5", "ugv-3", 1)
        beacon = PositionBeacon(self.session, Footprint(0, 1.0, 0.0))
        self.assertEqual(receiver.on_beacon(beacon, 0), ("before_ack", None))
        self.assertEqual(receiver.on_ack(RejoinAck(wrong), 0), "wrong_session")
        self.assertEqual(receiver.on_ack(RejoinAck(self.session), 0), "ack_accepted")
        self.assertEqual(receiver.on_ack(RejoinAck(self.session), 1), "duplicate_ack")
        self.assertEqual(receiver.on_beacon(PositionBeacon(wrong, beacon.footprint), 1),
                         ("wrong_session", None))
        self.assertEqual(receiver.on_beacon(beacon, MAX_AGE_TICKS), ("expired_beacon", None))
        future = PositionBeacon(self.session, Footprint(MAX_AGE_TICKS + 1, 1.0, 0.0))
        self.assertEqual(receiver.on_beacon(future, MAX_AGE_TICKS), ("invalid_beacon", None))


class HandshakeSimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)
        cls.results = {name: cls.run_case(name) for name in FAULTS}

    @staticmethod
    def run_case(name, **kwargs):
        controller = RejoinController(RUNS / "policy-seed-1",
                                      RUNS / "forecaster-seed-1" / "forecaster.pt")
        return simulate(controller, FAULTS[name], **kwargs)

    def test_retry_keeps_follower_stationary_until_ack_and_usable_beacon(self):
        result = self.results["ack-loss"]
        summary = result["summary"]
        self.assertEqual(summary["requests"], 2)
        self.assertEqual(summary["events"]["before_ack"], 1)
        self.assertEqual(summary["ack_tick"], 10)
        self.assertEqual(summary["first_beacon_tick"], 10)
        commands = [row for row in result["trace"] if row["event"] == "control"]
        self.assertEqual(commands[0]["tick"], 10)
        self.assertEqual(commands[0]["forwarded_ticks"], [0])
        self.assertIsNotNone(summary["reunion_tick"])

    def test_late_beacon_enters_controller_in_measurement_order_and_duplicate_does_not(self):
        result = self.results["combined"]
        commands = {row["tick"]: row for row in result["trace"] if row["event"] == "control"}
        self.assertEqual(commands[100]["forwarded_ticks"], [100])
        self.assertEqual(commands[105]["forwarded_ticks"], [50])
        self.assertEqual(commands[105]["cache_ticks"], [0, 50, 100])
        self.assertEqual(commands[107]["forwarded_ticks"], [])
        self.assertEqual(commands[107]["cache_ticks"], [0, 50, 100])
        self.assertEqual(result["summary"]["events"]["duplicate_beacon"], 1)
        self.assertLessEqual(result["summary"]["closest_m"], REUNION_RADIUS_M)
        decisions = result["summary"]["decisions"]
        self.assertGreater(decisions.get("bridge", 0) + decisions.get("control", 0), 0)

    def test_duplicate_alone_has_identical_controller_trace_to_clean_link(self):
        clean = [row for row in self.results["clean"]["trace"] if row["event"] == "control"]
        duplicate = self.results["duplicate-beacon"]
        self.assertEqual(duplicate["summary"]["events"]["duplicate_beacon"], 1)
        self.assertEqual([row for row in duplicate["trace"] if row["event"] == "control"], clean)
        self.assertEqual(duplicate["summary"]["reunion_tick"], self.results["clean"]["summary"]["reunion_tick"])

    def test_no_movement_without_ack_or_without_operator_enable(self):
        no_ack = self.results["no-ack"]["summary"]
        self.assertEqual(no_ack["events"]["discovery_timeout"], 1)
        self.assertIsNone(no_ack["start_tick"])
        self.assertEqual(no_ack["decisions"], {})

        no_enable = self.run_case("clean", operator_enable_tick=None)["summary"]
        self.assertIsNotNone(no_enable["ack_tick"])
        self.assertIsNotNone(no_enable["first_beacon_tick"])
        self.assertIsNone(no_enable["start_tick"])
        self.assertEqual(no_enable["decisions"], {})


if __name__ == "__main__":
    unittest.main()
