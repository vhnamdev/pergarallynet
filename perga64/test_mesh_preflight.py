"""Checks for relative clock measurements and timed discovery replies."""

import unittest

from .mesh_preflight import ClockEstimate, NS_PER_MS, estimate_clock, summarize_clock
from .rejoin_election import SourceOffer, SourceProbe
from .rejoin_udp import decode, encode


class MeshPreflightTests(unittest.TestCase):
    def test_clock_bounds_cover_asymmetric_delay(self):
        origin = 1_700_000_000_000_000_000
        ms = NS_PER_MS
        # The peer is 30 ms ahead. Path delays are 2 ms out and 8 ms back.
        estimate = estimate_clock(origin, (origin + 32 * ms, origin + 33 * ms), origin + 11 * ms, 11 * ms)
        self.assertEqual(estimate, ClockEstimate(22 * ms, 32 * ms))
        self.assertEqual(estimate.offset_ms, 27.0)
        self.assertEqual(estimate.uncertainty_ms, 5.0)
        self.assertEqual(summarize_clock([estimate], 35.0)["clock_status"], "within_budget")
        self.assertEqual(summarize_clock([estimate], 30.0)["clock_status"], "inconclusive")
        self.assertEqual(summarize_clock([estimate], 20.0)["clock_status"], "outside_budget")

    def test_discard_clock_jump_and_negative_delay(self):
        ms = NS_PER_MS
        self.assertIsNone(estimate_clock(0, (50 * ms, 51 * ms), 30 * ms, 10 * ms))
        self.assertIsNone(estimate_clock(0, (50 * ms, 70 * ms), 10 * ms, 10 * ms))
        self.assertEqual(summarize_clock([], 30.0)["clock_status"], "unmeasured")

    def test_timed_and_legacy_offers_roundtrip(self):
        probe = SourceProbe("ugv-5", 1)
        for offer in (SourceOffer(probe, "ugv-2"), SourceOffer(probe, "ugv-2", (100, 200))):
            self.assertEqual(decode(encode(offer)), offer)
        with self.assertRaises(ValueError):
            decode(b'[1,"offer","ugv-5",1,"ugv-2",200,100]')
