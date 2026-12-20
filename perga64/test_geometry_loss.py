"""Tests for the geometry loss and non-invasive waypoint logging."""

import unittest

import torch

from .evaluate_gate import score_commands
from .simulation import MAX_WHEEL_SPEED_MPS
from .train_geometry_loss import geometry_penalty, geometry_score
from .train_stress import dataset_plan, record


class GeometryLossTests(unittest.TestCase):
    def test_differentiable_score_matches_gate_score(self):
        commands = torch.tensor([[0.8, 0.4], [-0.2, 0.7], [0.0, 0.0]], dtype=torch.float64)
        expected = torch.tensor([[0.23, 0.42, 1.0], [-2.0, 0.6, 1.0], [0.0, 0.0, 0.0]],
                                dtype=torch.float64)
        actual_score = geometry_score(commands, expected)
        reference_score = score_commands(commands.numpy()[:, None, :] * MAX_WHEEL_SPEED_MPS,
                                         expected[:, :2].numpy())[:, 0]
        torch.testing.assert_close(actual_score, torch.from_numpy(reference_score))

    def test_only_worse_commands_with_valid_waypoints_are_penalized(self):
        reference = torch.tensor([[0.7, 0.7]])
        slow = torch.tensor([[0.0, 0.0]], requires_grad=True)
        waypoint = torch.tensor([[2.0, 0.0, 1.0]])
        self.assertEqual(geometry_penalty(reference, reference, waypoint).item(), 0.0)
        self.assertEqual(geometry_penalty(reference, slow, waypoint).item(), 0.0)
        error = geometry_penalty(slow, reference, waypoint)
        self.assertGreater(error.item(), 0.0)
        error.backward()
        self.assertTrue(torch.isfinite(slow.grad).all().item())
        self.assertLess(geometry_penalty(slow.detach() - slow.grad, reference, waypoint).item(), error.item())
        self.assertEqual(geometry_penalty(slow, reference, torch.zeros_like(waypoint)).item(), 0.0)

    def test_recording_extra_geometry_does_not_change_actions_or_features(self):
        case = dataset_plan("train", 1, seed=64)[0]
        features, actions, _ = record(case)
        same_features, same_actions, waypoints = record(case, with_waypoints=True)
        self.assertTrue(torch.equal(features, same_features))
        self.assertTrue(torch.equal(actions, same_actions))
        self.assertEqual(waypoints.shape, (len(actions), 3))
        self.assertTrue(waypoints[:, 2].any().item())


if __name__ == "__main__":
    unittest.main()
