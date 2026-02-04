"""DeepFM model for ranking"""

import torch
import torch.nn as nn

from .fm_layer import FMLayer
from .dnn_layer import DNNLayer


class DeepFM(nn.Module):
    """DeepFM: Factorization Machine + Deep Neural Network"""

    def __init__(self, config: dict):
        super().__init__()

        self.embedding_dim = config['embedding_dim']
        self.features = config['features']

        self.embeddings = nn.ModuleDict()
        for feature_name, num_categories in self.features.items():
            self.embeddings[feature_name] = nn.Embedding(
                num_categories,
                self.embedding_dim
            )

        self.fm_layer = FMLayer()

        total_embedding_dim = len(self.features) * self.embedding_dim
        self.dnn_layer = DNNLayer(
            input_dim=total_embedding_dim,
            hidden_dims=config['hidden_dims'],
            dropout=config['dropout']
        )

        final_input_dim = 1 + self.dnn_layer.output_dim
        self.output_layer = nn.Linear(final_input_dim, 1)

    def forward(self, features: dict):
        """
        Args:
            features: dict of feature tensors

        Returns:
            output: (batch_size, 1) predicted probability
        """
        embeddings = []
        for feature_name in self.features.keys(): # Each embedding lookup only retrieves the row corresponding to the active category; Memory efficient: Don't need to create a massive one-hot vector
            if feature_name in features:
                emb = self.embeddings[feature_name](features[feature_name])
                embeddings.append(emb)

        fm_output = self.fm_layer(embeddings)

        dnn_input = torch.cat(embeddings, dim=-1)
        dnn_output = self.dnn_layer(dnn_input)

        combined = torch.cat([fm_output, dnn_output], dim=-1)

        output = self.output_layer(combined)
        output = torch.sigmoid(output)

        return output.squeeze(-1)
