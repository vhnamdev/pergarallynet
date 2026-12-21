"""Architecture ablations of the bilateral policy (same interface as model.BilateralPolicy).

PERGA_VARIANT selects the variant at train and evaluation time:
  d64   the paper model (64 layers, GRU at the middle)
  d16   16 layers: input, 6 residual, GRU, 7 residual, readout
  d4    4 layers: input, GRU, 1 residual, readout (shallow GRU)
  mlp64 64 layers with the GRU replaced by a memoryless linear layer (no recurrence)
  nokf  the paper model with the 6 Kalman-state inputs (features 15-20) zeroed at train and test
  d4nokf, mlp64nokf  d4 / mlp64 with the Kalman-state inputs zeroed (does depth or memory matter
        once the network must carry the history itself?)
"""

import os

import torch
from torch import nn

from . import model as base

VARIANTS = {"d64": (30, 31, True), "d16": (6, 7, True), "d4": (0, 1, True), "mlp64": (30, 31, False), "nokf": (30, 31, True),
            "d4nokf": (0, 1, True), "mlp64nokf": (30, 31, False)}


class VariantPolicy(base.BilateralPolicy):
    def __init__(self, *, bridge: bool, feature_count: int = base.FEATURES, variant: str | None = None):
        super().__init__(bridge=bridge, feature_count=feature_count)
        self.variant = variant or os.environ.get("PERGA_VARIANT", "d64")
        n1, n2, recurrent = VARIANTS[self.variant]
        W = base.WIDTH
        self.before_memory = nn.ModuleList(nn.Linear(W, W) for _ in range(n1))
        self.after_memory = nn.ModuleList(nn.Linear(W, W) for _ in range(n2))
        self.recurrent = recurrent
        if not recurrent:
            self.memory = None
            self.memory_linear = nn.Linear(W, W)

    def forward(self, features, state=None):
        if self.variant.endswith("nokf"):
            features = features.clone()
            features[..., 14:] = 0.0
        if self.recurrent:
            return super().forward(features, state)
        encoded = torch.tanh(self.input_layer(features))
        for layer in self.before_memory:
            encoded = encoded + 0.15 * torch.nn.functional.silu(layer(encoded))
        decoded = torch.tanh(self.memory_linear(self.memory_input(encoded)))
        for layer in self.after_memory:
            decoded = decoded + 0.15 * torch.nn.functional.silu(layer(decoded))
        b = features.shape[0] * features.shape[2]
        return torch.tanh(self.readout(decoded)).squeeze(-1), torch.zeros(1, b, base.WIDTH)
