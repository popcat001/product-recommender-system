"""Item tower for two-tower model"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ItemTower(nn.Module):
    """Neural network encoder for item features"""

    def __init__(self, num_items: int, num_categories: int, num_brands: int,
                 embedding_dim: int = 128, hidden_dims: list = None, dropout: float = 0.2):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 128]

        self.embedding_dim = embedding_dim

        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.category_embedding = nn.Embedding(num_categories, 32)
        self.brand_embedding = nn.Embedding(num_brands, 32)

        input_dim = embedding_dim + 32 + 32 + 2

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

        layers.append(nn.Linear(prev_dim, embedding_dim))

        self.mlp = nn.Sequential(*layers)

    def forward(self, item_id, category, brand, price, popularity):
        """
        Args:
            item_id: (batch_size,)
            category: (batch_size,)
            brand: (batch_size,)
            price: (batch_size,)
            popularity: (batch_size,)

        Returns:
            item_embedding: (batch_size, embedding_dim)
        """
        item_emb = self.item_embedding(item_id)
        cat_emb = self.category_embedding(category)
        brand_emb = self.brand_embedding(brand)

        price = price.unsqueeze(-1)
        popularity = popularity.unsqueeze(-1)

        concat_features = torch.cat([item_emb, cat_emb, brand_emb, price, popularity], dim=-1)

        output = self.mlp(concat_features)

        output = F.normalize(output, p=2, dim=-1)

        return output
