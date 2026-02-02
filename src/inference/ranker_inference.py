"""Inference for DeepFM ranker model"""

import torch
import pandas as pd
from pathlib import Path
from typing import List, Tuple

from ..models.ranker.deepfm import DeepFM


class RankerInference:
    """Ranker inference using DeepFM model"""

    def __init__(self, model_path: str, config: dict, device: str = 'cpu'):
        self.device = device
        self.config = config

        print("Loading ranker model...")
        self.model = DeepFM(config)
        checkpoint = torch.load(model_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        print("✓ Model loaded")

    def rank(self, user_features: dict, candidates: List[Tuple[int, float]],
            items_df: pd.DataFrame, top_k: int = 150) -> List[Tuple[int, float]]:
        """
        Rank candidate items using DeepFM

        Args:
            user_features: dict with user feature values
            candidates: list of (item_id, preranker_score) tuples
            items_df: DataFrame with item features (indexed by item_id)
            top_k: Number of top candidates to return

        Returns:
            ranked_candidates: list of (item_id, score) tuples
        """
        if len(candidates) == 0:
            return []

        item_ids = [c[0] for c in candidates]
        items = items_df.loc[item_ids]

        batch_features = {
            'user_id': torch.tensor([user_features['user_id']] * len(item_ids),
                                   dtype=torch.long).to(self.device),
            'age_group': torch.tensor([user_features['age_group']] * len(item_ids),
                                     dtype=torch.long).to(self.device),
            'location': torch.tensor([user_features['location']] * len(item_ids),
                                    dtype=torch.long).to(self.device),
            'item_id': torch.tensor(items.index.values, dtype=torch.long).to(self.device),
            'category': torch.tensor(items['category'].values, dtype=torch.long).to(self.device),
            'brand': torch.tensor(items['brand'].values, dtype=torch.long).to(self.device),
        }

        with torch.no_grad():
            scores = self.model(batch_features).cpu().numpy()

        ranked_indices = scores.argsort()[::-1][:top_k]

        ranked_candidates = [
            (item_ids[i], float(scores[i]))
            for i in ranked_indices
        ]

        return ranked_candidates

    def batch_rank(self, users_df: pd.DataFrame, candidates_dict: dict,
                  items_df: pd.DataFrame, top_k: int = 150) -> dict:
        """
        Rank candidates for multiple users

        Args:
            users_df: DataFrame with user features
            candidates_dict: dict mapping user_id to list of (item_id, score)
            items_df: DataFrame with item features
            top_k: Number of top candidates per user

        Returns:
            results: dict mapping user_id to list of (item_id, score)
        """
        results = {}

        for _, user in users_df.iterrows():
            user_id = int(user['user_id'])
            user_features = {
                'user_id': user_id,
                'age_group': int(user['age_group']),
                'location': int(user['location']),
            }

            if user_id in candidates_dict:
                candidates = candidates_dict[user_id]
                ranked = self.rank(user_features, candidates, items_df, top_k)
                results[user_id] = ranked

        return results
