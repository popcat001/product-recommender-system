"""Deep Neural Network layer for DeepFM"""

import torch
import torch.nn as nn


class DNNLayer(nn.Module):
    """Deep neural network component"""

    def __init__(self, input_dim: int, hidden_dims: list = None,
                 dropout: float = 0.2):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        self.mlp = nn.Sequential(*layers)
        self.output_dim = prev_dim

    def forward(self, x):
        """
        Args:
            x: (batch_size, input_dim)

        Returns:
            output: (batch_size, output_dim)
        """
        return self.mlp(x)
