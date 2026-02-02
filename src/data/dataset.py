"""PyTorch Dataset classes for recommendation models"""

import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path


class TwoTowerDataset(Dataset):
    """Dataset for two-tower model training"""

    def __init__(self, interactions_path: str, users_path: str, items_path: str,
                 num_negatives: int = 4):
        """
        Args:
            interactions_path: Path to interactions parquet file
            users_path: Path to users parquet file
            items_path: Path to items parquet file
            num_negatives: Number of negative samples per positive
        """
        self.interactions = pd.read_parquet(interactions_path)
        self.users = pd.read_parquet(users_path)
        self.items = pd.read_parquet(items_path)
        self.num_negatives = num_negatives

        self.users.set_index('user_id', inplace=True)
        self.items.set_index('item_id', inplace=True)

        self.positive_interactions = self.interactions[
            self.interactions['label'] == 1
        ].reset_index(drop=True)

        self.all_item_ids = self.items.index.values

        self.user_interacted_items = (
            self.interactions.groupby('user_id')['item_id']
            .apply(set)
            .to_dict()
        )

    def __len__(self):
        return len(self.positive_interactions)

    def __getitem__(self, idx):
        """
        Returns:
            user_features: dict of user features
            pos_item_features: dict of positive item features
            neg_item_features: dict of negative item features (num_negatives,)
        """
        interaction = self.positive_interactions.iloc[idx]
        user_id = interaction['user_id']
        pos_item_id = interaction['item_id']

        user = self.users.loc[user_id]
        pos_item = self.items.loc[pos_item_id]

        user_items = self.user_interacted_items.get(user_id, set())
        available_items = np.setdiff1d(self.all_item_ids, list(user_items))

        if len(available_items) < self.num_negatives:
            available_items = self.all_item_ids

        neg_item_ids = np.random.choice(
            available_items,
            size=self.num_negatives,
            replace=False
        )

        user_features = {
            'user_id': torch.tensor(user_id, dtype=torch.long),
            'age_group': torch.tensor(user['age_group'], dtype=torch.long),
            'location': torch.tensor(user['location'], dtype=torch.long),
        }

        pos_item_features = {
            'item_id': torch.tensor(pos_item_id, dtype=torch.long),
            'category': torch.tensor(pos_item['category'], dtype=torch.long),
            'brand': torch.tensor(pos_item['brand'], dtype=torch.long),
            'price': torch.tensor(pos_item['price'], dtype=torch.float32),
            'popularity': torch.tensor(pos_item['popularity'], dtype=torch.float32),
        }

        neg_items = self.items.loc[neg_item_ids]
        neg_item_features = {
            'item_id': torch.tensor(neg_item_ids, dtype=torch.long),
            'category': torch.tensor(neg_items['category'].values, dtype=torch.long),
            'brand': torch.tensor(neg_items['brand'].values, dtype=torch.long),
            'price': torch.tensor(neg_items['price'].values, dtype=torch.float32),
            'popularity': torch.tensor(neg_items['popularity'].values, dtype=torch.float32),
        }

        return user_features, pos_item_features, neg_item_features


class RankerDataset(Dataset):
    """Dataset for DeepFM ranker training"""

    def __init__(self, interactions_path: str, users_path: str, items_path: str):
        """
        Args:
            interactions_path: Path to interactions parquet file
            users_path: Path to users parquet file
            items_path: Path to items parquet file
        """
        self.interactions = pd.read_parquet(interactions_path)
        self.users = pd.read_parquet(users_path)
        self.items = pd.read_parquet(items_path)

        self.users.set_index('user_id', inplace=True)
        self.items.set_index('item_id', inplace=True)

    def __len__(self):
        return len(self.interactions)

    def __getitem__(self, idx):
        """
        Returns:
            features: dict of all features
            label: binary label
        """
        interaction = self.interactions.iloc[idx]
        user_id = interaction['user_id']
        item_id = interaction['item_id']
        label = interaction['label']

        user = self.users.loc[user_id]
        item = self.items.loc[item_id]

        features = {
            'user_id': torch.tensor(user_id, dtype=torch.long),
            'age_group': torch.tensor(user['age_group'], dtype=torch.long),
            'location': torch.tensor(user['location'], dtype=torch.long),
            'item_id': torch.tensor(item_id, dtype=torch.long),
            'category': torch.tensor(item['category'], dtype=torch.long),
            'brand': torch.tensor(item['brand'], dtype=torch.long),
            'price': torch.tensor(item['price'], dtype=torch.float32),
            'popularity': torch.tensor(item['popularity'], dtype=torch.float32),
        }

        return features, torch.tensor(label, dtype=torch.float32)


def collate_fn_two_tower(batch):
    """Custom collate function for two-tower dataset"""
    user_features = {}
    pos_item_features = {}
    neg_item_features = {}

    for key in batch[0][0].keys():
        user_features[key] = torch.stack([item[0][key] for item in batch])

    for key in batch[0][1].keys():
        pos_item_features[key] = torch.stack([item[1][key] for item in batch])

    for key in batch[0][2].keys():
        neg_item_features[key] = torch.stack([item[2][key] for item in batch])

    return user_features, pos_item_features, neg_item_features


def collate_fn_ranker(batch):
    """Custom collate function for ranker dataset"""
    features = {}
    labels = []

    for key in batch[0][0].keys():
        features[key] = torch.stack([item[0][key] for item in batch])

    labels = torch.stack([item[1] for item in batch])

    return features, labels
