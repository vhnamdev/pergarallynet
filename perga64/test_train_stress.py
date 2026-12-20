"""Check matched split coverage, footprint input semantics and teacher parity."""

from collections import Counter
import unittest

import torch

from .evaluate_intercept import rollout
from .evaluate_stress import CHANNELS, COURSES, NOISE_LEVELS
from .footprint import Footprint
from .simulation import DT
from .splits import SPLITS
from .train_stress import FEATURE_COUNT, dataset_plan, encode_history, record, world_from_row


class StressTrainingTests(unittest.TestCase):
    def test_train_and_full_validation_are_balanced_and_disjoint(self):
        train = dataset_plan("train", 4, seed=64)
        validation = dataset_plan("val", len(SPLITS["val"]), seed=64)
        cells = len(COURSES) * len(CHANNELS) * len(NOISE_LEVELS)
        for rows, count, split in ((train, 4, "train"), (validation, 24, "val")):
            groups = Counter((r["course"], r["channel"], r["noise_std_m"]) for r in rows)
            self.assertEqual(len(groups), cells)
            self.assertEqual(set(groups.values()), {count})
            self.assertEqual(len({tuple(row.items()) for row in rows}), len(rows))
            self.assertEqual({row["seed"] for row in rows}, set(SPLITS[split]))

    def test_history_is_newest_first_and_mirrors_lateral_features(self):
        row = dataset_plan("train", 1, seed=64)[0]
        world = world_from_row(row)
        world.tick = 60
        world.cache.extend((Footprint(0, 1, 2), Footprint(50, 3, -1)))
        left, right = encode_history(world, fresh=False)
        self.assertEqual(len(left), FEATURE_COUNT)
        self.assertAlmostEqual(left[3], 0.3)
        self.assertAlmostEqual(left[4], -0.1)
        self.assertAlmostEqual(right[4], 0.1)
        self.assertLess(left[5], left[9])
        self.assertEqual(left[10:], (0.0,) * 4)

    def test_demonstrations_match_the_baseline_rollout(self):
        row = next(r for r in dataset_plan("train", 1, seed=64)
                   if r["course"] == "turn_90_mid" and r["channel"] == "bursts")
        world = world_from_row(row)
        baseline = rollout(world.scenario, "constant_acceleration")
        features, labels, _ = record(row)
        self.assertEqual(features.shape, (len(labels), 2, FEATURE_COUNT))
        self.assertEqual(round(len(labels) * DT, 1), baseline["seconds"])
        self.assertTrue(torch.isfinite(labels).all())


if __name__ == "__main__":
    unittest.main()
