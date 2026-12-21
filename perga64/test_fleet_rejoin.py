"""Verify source election, UDP routing and controller state on failover."""

import unittest
from contextlib import ExitStack
from random import Random

import torch

from .rejoin_election import SourceElection, SourceOffer
from .rejoin_runtime import RejoinController
from .rejoin_udp import UdpPeer, decode, packet_sender
from .simulate_fleet_rejoin import ROSTER, RUNS, simulate_fleet


class FleetRejoinTests(unittest.TestCase):
    def test_election_draws_only_from_current_roster_replies(self):
        choices = set()
        for seed in range(20):
            election = SourceElection("ugv-5", ROSTER, Random(seed))
            old = election.begin()
            probe = election.begin()
            election.on_offer(SourceOffer(old, "ugv-3"))
            election.on_offer(SourceOffer(probe, "external"))
            election.on_offer(SourceOffer(probe, "ugv-1"))
            election.on_offer(SourceOffer(probe, "ugv-4"))
            choices.add(election.choose().leader_id)
        self.assertEqual(choices, {"ugv-1", "ugv-4"})

    def test_udp_loopback_recovers_without_mixing_sources(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        with ExitStack() as stack:
            peers = {name: stack.enter_context(UdpPeer(("127.0.0.1", 0)))
                     for name in (*ROSTER, "ugv-5")}
            roster = {name: peer.address for name, peer in peers.items()}

            def relay(destination, packet):
                peers[packet_sender(packet)].send(packet, roster[destination])
                return peers[destination].receive(roster)

            result = simulate_fleet(
                lambda: RejoinController(RUNS / "policy-seed-1", RUNS / "forecaster-seed-1" / "forecaster.pt"),
                seed=7, crash_at=68, relay=relay,
            )
        trace = result["trace"]
        selected = [row for row in trace if row["event"] == "source_selected"]
        self.assertEqual([row["source"] for row in selected], ["ugv-3", "ugv-1"])
        lost_tick, = [row["tick"] for row in trace if row["event"] == "source_lost"]
        controls = {row["tick"]: row for row in trace if row["event"] == "control"}
        handoff = selected[1]["tick"]
        self.assertTrue(all(tick not in controls for tick in range(lost_tick, handoff)))
        self.assertEqual(controls[handoff]["cache_ticks"], [handoff])
        self.assertTrue(any(row["event"] == "wrong_session" and row["source"] == "ugv-3" for row in trace))
        self.assertIsNotNone(result["reunion_tick"])

    def test_no_reply_leaves_the_follower_stationary(self):
        def unexpected_controller():
            self.fail("controller started without a beacon source")

        result = simulate_fleet(unexpected_controller, seed=7, offline=ROSTER)
        self.assertFalse(any(row["event"] == "control" for row in result["trace"]))
        self.assertIsNone(result["reunion_tick"])

    def test_udp_rejects_unknown_endpoint_and_invalid_packet(self):
        election = SourceElection("ugv-5", ROSTER, Random(7))
        with UdpPeer(("127.0.0.1", 0)) as sender, UdpPeer(("127.0.0.1", 0)) as receiver:
            sender.send(election.begin(), receiver.address)
            with self.assertRaises(ValueError):
                receiver.receive({"ugv-5": receiver.address})
        with self.assertRaises(ValueError):
            decode(b'[1,"beacon","ugv-5",1,"ugv-1",0,NaN,0]')
