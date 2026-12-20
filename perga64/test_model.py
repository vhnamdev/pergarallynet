"""Checks for layer count, bridge isolation and temporal state semantics."""

import unittest

import torch
from torch import nn

from .model import BilateralPolicy, LAYER_COUNT, encode
from .simulation import Observation


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_both_models_have_same_depth_and_parameter_shapes(self):
        bridge = BilateralPolicy(bridge=True)
        control = BilateralPolicy(bridge=False)
        for model in (bridge, control):
            layers = [layer for layer in model.modules() if isinstance(layer, (nn.Linear, nn.GRU))]
            self.assertEqual(len(layers), LAYER_COUNT)
            self.assertIs(layers[31], model.memory)
        self.assertEqual({k: v.shape for k, v in bridge.state_dict().items()},
                         {k: v.shape for k, v in control.state_dict().items()})

    def test_bridge_replaces_only_last_four_inputs_on_each_side(self):
        features = torch.arange(32).reshape(1, 1, 2, 16)
        bridged = BilateralPolicy(bridge=True).memory_input(features)
        torch.testing.assert_close(bridged[..., :12], features[..., :12])
        torch.testing.assert_close(bridged[..., 12:], features.flip(-2)[..., 12:])
        torch.testing.assert_close(BilateralPolicy(bridge=False).memory_input(features), features)

    def test_mirroring_observation_swaps_output_wheels(self):
        observations = torch.tensor([[encode(Observation(0.8, 0.2)),
                                      encode(Observation(None, -0.1))]])
        mirrored = torch.tensor([[encode(Observation(-0.8, -0.2)),
                                  encode(Observation(None, 0.1))]])
        for bridge in (False, True):
            model = BilateralPolicy(bridge=bridge)
            with torch.inference_mode():
                original, _ = model(observations)
                flipped, _ = model(mirrored)
            torch.testing.assert_close(flipped, original.flip(-1))

    def test_stepwise_inference_preserves_memory(self):
        features = torch.randn(2, 3, 2, 4)
        for bridge in (False, True):
            model = BilateralPolicy(bridge=bridge)
            with torch.inference_mode():
                complete, final = model(features)
                prefix, state = model(features[:, :2])
                suffix, streamed = model(features[:, 2:], state)
            torch.testing.assert_close(complete, torch.cat((prefix, suffix), dim=1))
            torch.testing.assert_close(final, streamed)


if __name__ == "__main__":
    unittest.main()
