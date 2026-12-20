"""Checks for DAgger data hygiene and closed-loop label collection."""

from dataclasses import replace
from math import atan2
import unittest
from unittest.mock import PropertyMock, patch

import torch

from .footprint import FootprintWorld
from .simulation import Pose
from .train_dagger import collect, epoch_order, make_dataset
from .train_stress import dataset_plan, world_from_row


class StopPolicy(torch.nn.Module):
    def forward(self, features, state=None):
        size, seconds = features.shape[:2]
        return features.new_zeros((size, seconds, 2)), features.new_zeros((1, size * 2, 16))


class DaggerTests(unittest.TestCase):
    def test_collection_rejects_validation_before_simulation(self):
        row = dataset_plan("val", 1, seed=64)[0]
        with self.assertRaisesRegex(ValueError, "training seeds"):
            collect(StopPolicy(), [row])

    def test_teacher_labels_do_not_move_the_simulated_rover(self):
        row = dataset_plan("train", 1, seed=64)[0]
        scenario = world_from_row(row).scenario
        gx, gy = scenario.group_position(0)
        pose = Pose(gx - 2.0, gy - 1.0, atan2(1.0, 2.0))
        world = FootprintWorld(replace(scenario, initial_pose=pose))

        with patch("perga64.train_dagger.world_from_row", return_value=world):
            with patch.object(FootprintWorld, "done", new_callable=PropertyMock,
                              side_effect=lambda: world.tick >= 3):
                records, counts = collect(StopPolicy(), [row])
        features, labels, _ = make_dataset(records)[0]
        self.assertEqual(features.shape, (3, 2, 14))
        self.assertTrue((labels[:, 0] > 0).all().item())
        self.assertEqual(world.pose.x_m, pose.x_m)
        self.assertEqual(world.pose.y_m, pose.y_m)
        self.assertEqual(counts["steps"], 3)
        self.assertFalse(labels.is_inference())

    def test_bucketing_is_repeatable_and_drops_no_trajectory(self):
        episodes = [(range(i), None, None) for i in range(41)]
        first = epoch_order(episodes, 100)
        self.assertEqual(first, epoch_order(episodes, 100))
        self.assertEqual(sorted(first), list(range(len(episodes))))


if __name__ == "__main__":
    unittest.main()
