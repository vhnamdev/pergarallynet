"""Check cached position semantics and the two geometric target selectors."""

from dataclasses import replace
from math import hypot, pi
import unittest

from .footprint import BEACON_TICKS, FootprintScenario, FootprintWorld, encode, reference
from .simulation import Outage, Pose


class FootprintTests(unittest.TestCase):
    def test_fresh_beacon_is_recorded_once_and_motion_does_not_move_the_mark(self):
        world = FootprintWorld(FootprintScenario.from_seed(0))
        first = world.observe()
        self.assertTrue(first.fresh)
        self.assertEqual(world.observe(), first)
        self.assertEqual(len(world.cache), 1)
        world.tick = 1
        world.pose = replace(world.pose, heading_rad=world.pose.heading_rad + pi / 2)
        rotated = world.observe()
        self.assertFalse(rotated.fresh)
        self.assertAlmostEqual(rotated.target.forward_m, first.target.left_m)
        self.assertAlmostEqual(rotated.target.left_m, -first.target.forward_m)
        self.assertEqual(rotated.target.age_ticks, 1)

    def test_lost_beacon_leaves_cache_intact(self):
        scenario = FootprintScenario.from_seed(0)
        blocked = replace(scenario.channel, outages=(Outage(BEACON_TICKS, BEACON_TICKS + 20),))
        world = FootprintWorld(replace(scenario, channel=blocked))
        first = world.observe()
        world.tick = BEACON_TICKS
        lost = world.observe()
        self.assertFalse(lost.fresh)
        self.assertEqual(lost.target.forward_m, first.target.forward_m)
        self.assertEqual(lost.target.age_ticks, BEACON_TICKS)
        self.assertEqual(world.beacons_received, 1)

    def test_latest_skips_the_previous_mark_while_fifo_keeps_it(self):
        scenario = FootprintScenario.from_seed(0)
        scenario = replace(scenario, channel=replace(scenario.channel, outages=()))
        latest = FootprintWorld(scenario)
        fifo = FootprintWorld(scenario, route="fifo")
        self.assertEqual(latest.observe(), fifo.observe())
        latest.tick = fifo.tick = BEACON_TICKS
        newest = latest.observe()
        oldest = fifo.observe()
        self.assertEqual(newest.target.age_ticks, 0)
        self.assertEqual(oldest.target.age_ticks, BEACON_TICKS)
        self.assertNotEqual(newest.target.forward_m, oldest.target.forward_m)

    def test_vector_and_reference_turn_toward_group_to_the_left(self):
        scenario = FootprintScenario.from_seed(0)
        world = FootprintWorld(replace(scenario, initial_pose=Pose(0.0, -10.0, 0.0)))
        observation = world.observe()
        self.assertGreater(observation.target.left_m, 0.0)
        features = encode(observation)
        self.assertEqual(features[0][3], -features[1][3])
        self.assertGreater(hypot(observation.target.forward_m, observation.target.left_m), 6)
        command = reference(observation)
        self.assertGreater(command.right_mps, command.left_mps)


if __name__ == "__main__":
    unittest.main()
