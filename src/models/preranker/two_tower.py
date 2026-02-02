"""Two-tower model for retrieval"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .user_tower import UserTower
from .item_tower import ItemTower


class TwoTowerModel(nn.Module):
    """Two-tower retrieval model with contrastive learning"""

    def __init__(self, config: dict):
        super().__init__()

        self.user_tower = UserTower(
            num_users=config['num_users'],
            num_age_groups=config['num_age_groups'],
            num_locations=config['num_locations'],
            embedding_dim=config['embedding_dim'],
            hidden_dims=config['hidden_dims'],
            dropout=config['dropout']
        )

        self.item_tower = ItemTower(
            num_items=config['num_items'],
            num_categories=config['num_categories'],
            num_brands=config['num_brands'],
            embedding_dim=config['embedding_dim'],
            hidden_dims=config['hidden_dims'],
            dropout=config['dropout']
        )

        self.temperature = config['temperature']

    def forward(self, user_features: dict, item_features: dict):
        """
        Args:
            user_features: dict with keys ['user_id', 'age_group', 'location']
            item_features: dict with keys ['item_id', 'category', 'brand', 'price', 'popularity']

        Returns:
            user_emb: (batch_size, embedding_dim)
            item_emb: (batch_size, embedding_dim)
        """
        user_emb = self.user_tower(
            user_features['user_id'],
            user_features['age_group'],
            user_features['location']
        )

        item_emb = self.item_tower(
            item_features['item_id'],
            item_features['category'],
            item_features['brand'],
            item_features['price'],
            item_features['popularity']
        )

        return user_emb, item_emb

    def compute_similarity(self, user_emb, item_emb):
        """
        Compute similarity scores between user and item embeddings

        Args:
            user_emb: (batch_size, embedding_dim)
            item_emb: (batch_size, embedding_dim) or (num_items, embedding_dim)

        Returns:
            similarity: (batch_size, batch_size) or (batch_size, num_items)
        """
        user_emb = F.normalize(user_emb, p=2, dim=-1)
        item_emb = F.normalize(item_emb, p=2, dim=-1)

        similarity = torch.matmul(user_emb, item_emb.T) / self.temperature

        return similarity

    def compute_loss(self, user_emb, pos_item_emb, neg_item_emb=None):
        """
        Compute contrastive loss (InfoNCE)

        Args:
            user_emb: (batch_size, embedding_dim)
            pos_item_emb: (batch_size, embedding_dim)
            neg_item_emb: (batch_size, num_negatives, embedding_dim) or None

        Returns:
            loss: scalar
        """
        batch_size = user_emb.size(0)

        if neg_item_emb is not None:
            num_negatives = neg_item_emb.size(1)
            neg_item_emb = neg_item_emb.view(batch_size * num_negatives, -1)
            all_item_emb = torch.cat([pos_item_emb, neg_item_emb], dim=0)
        else:
            all_item_emb = pos_item_emb

        similarity = self.compute_similarity(user_emb, all_item_emb)

        labels = torch.arange(batch_size, device=user_emb.device)

        loss = F.cross_entropy(similarity, labels)

        return loss
