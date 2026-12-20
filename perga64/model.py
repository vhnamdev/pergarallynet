"""Two mirrored 64-layer policies that differ only in the inputs to layer 32."""

from math import cos, sin

import torch
from torch import Tensor, nn

from .simulation import MAX_WHEEL_SPEED_MPS, WHEELBASE_M, Observation

WIDTH = 16
CROSS_WIDTH = 4
FEATURES = 4
LAYER_COUNT = 64


def encode(observation: Observation) -> tuple[tuple[float, ...], tuple[float, ...]]:
    bearing = observation.bearing_rad
    forward = cos(bearing) if bearing is not None else 0.0
    lateral = sin(bearing) if bearing is not None else 0.0
    yaw = observation.yaw_rate_rad_s / (2 * MAX_WHEEL_SPEED_MPS / WHEELBASE_M)
    valid = float(observation.has_reply)
    return (valid, forward, lateral, yaw), (valid, forward, -lateral, -yaw)


class BilateralPolicy(nn.Module):
    def __init__(self, *, bridge: bool, feature_count: int = FEATURES):
        super().__init__()
        self.bridge = bridge
        self.input_layer = nn.Linear(feature_count, WIDTH)  # Layer 1.
        self.before_memory = nn.ModuleList(nn.Linear(WIDTH, WIDTH) for _ in range(30))
        self.memory = nn.GRU(WIDTH, WIDTH, batch_first=True)  # Layer 32.
        self.after_memory = nn.ModuleList(nn.Linear(WIDTH, WIDTH) for _ in range(31))
        self.readout = nn.Linear(WIDTH, 1)  # Layer 64.
        # Start with a range of retention times. The GRU learns these biases.
        with torch.no_grad():
            self.memory.bias_ih_l0[WIDTH:2 * WIDTH].copy_(torch.linspace(2.2, 4.8, WIDTH))
            self.memory.bias_hh_l0[WIDTH:2 * WIDTH].zero_()

    def memory_input(self, features: Tensor) -> Tensor:
        if self.bridge:
            return torch.cat((features[..., :-CROSS_WIDTH],
                              features.flip(-2)[..., -CROSS_WIDTH:]), dim=-1)
        return features

    def forward(self, features: Tensor, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Map [batch, time, side, feature] to normalized wheel speeds and GRU state."""
        encoded = torch.tanh(self.input_layer(features))
        for layer in self.before_memory:
            encoded = encoded + 0.15 * torch.nn.functional.silu(layer(encoded))

        batch, steps, sides, width = encoded.shape
        memory_input = self.memory_input(encoded).transpose(1, 2).reshape(batch * sides, steps, width)
        remembered, next_state = self.memory(memory_input, state)
        decoded = remembered.reshape(batch, sides, steps, width).transpose(1, 2)
        for layer in self.after_memory:
            decoded = decoded + 0.15 * torch.nn.functional.silu(layer(decoded))
        return torch.tanh(self.readout(decoded)).squeeze(-1), next_state
