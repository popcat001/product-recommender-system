"""User tower for two-tower model"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class UserTower(nn.Module):
    """Neural network encoder for user features"""

    def __init__(self, num_users: int, num_age_groups: int, num_locations: int,
                 embedding_dim: int = 128, hidden_dims: list = None, dropout: float = 0.2):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 128]

        self.embedding_dim = embedding_dim

        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.age_group_embedding = nn.Embedding(num_age_groups, 16)
        self.location_embedding = nn.Embedding(num_locations, 32)

        input_dim = embedding_dim + 16 + 32

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.BatchNorm1d(hidden_dim)
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, embedding_dim)) # The final layer is a plain Linear without ReLU/Dropout/BatchNorm

        self.mlp = nn.Sequential(*layers)

    def forward(self, user_id, age_group, location):
        """
        Args:
            user_id: (batch_size,)
            age_group: (batch_size,)
            location: (batch_size,)

        Returns:
            user_embedding: (batch_size, embedding_dim)
        """
        user_emb = self.user_embedding(user_id)
        age_emb = self.age_group_embedding(age_group)
        loc_emb = self.location_embedding(location)

        concat_features = torch.cat([user_emb, age_emb, loc_emb], dim=-1)

        output = self.mlp(concat_features)

        output = F.normalize(output, p=2, dim=-1)

        return output
