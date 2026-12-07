"""Step 17 PyTorch cancellation-challenger model."""
from __future__ import annotations
from torch import nn

class CancelRiskMLP(nn.Module):
    """Two-hidden-layer classifier returning one logit per order."""
    def __init__(self, input_features: int) -> None:
        super().__init__()
        if not isinstance(input_features, int) or input_features < 1:
            raise ValueError("input_features must be a positive integer")
        self.network = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, mode="fan_in", nonlinearity="relu")
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, features):
        return self.network(features)

def parameter_count_formula(input_features: int) -> int:
    """Linear weights/biases plus BatchNorm trainable scale/shift."""
    linear = (input_features * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
    batch_norm = 2 * 64 + 2 * 32
    return linear + batch_norm
