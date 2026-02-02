"""Inference for two-tower pre-ranker model"""

import torch
import numpy as np
from pathlib import Path
import pandas as pd

from ..models.preranker.two_tower import TwoTowerModel
from ..utils.vector_store import FAISSVectorStore


class PrerankerInference:
    """Pre-ranker inference using two-tower model + FAISS"""

    def __init__(self, model_path: str, index_path: str, config: dict,
                 device: str = 'cpu'):
        self.device = device
        self.config = config

        print("Loading pre-ranker model...")
        self.model = TwoTowerModel(config)
        checkpoint = torch.load(model_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        print("✓ Model loaded")

        print("Loading FAISS index...")
        self.vector_store = FAISSVectorStore(embedding_dim=config['embedding_dim'])
        self.vector_store.load(index_path)
        print("✓ FAISS index loaded")

    def get_user_embedding(self, user_features: dict):
        """
        Compute user embedding

        Args:
            user_features: dict with keys ['user_id', 'age_group', 'location']

        Returns:
            user_embedding: (embedding_dim,) numpy array
        """
        with torch.no_grad():
            user_features_tensor = {
                k: torch.tensor([v], dtype=torch.long).to(self.device)
                for k, v in user_features.items()
            }

            user_emb = self.model.user_tower(
                user_features_tensor['user_id'],
                user_features_tensor['age_group'],
                user_features_tensor['location']
            )

            return user_emb.cpu().numpy()[0]

    def retrieve(self, user_features: dict, top_k: int = 1500):
        """
        Retrieve top-k candidate items for a user

        Args:
            user_features: dict with keys ['user_id', 'age_group', 'location']
            top_k: Number of candidates to retrieve

        Returns:
            candidates: list of (item_id, score) tuples
        """
        user_emb = self.get_user_embedding(user_features)

        item_ids, scores = self.vector_store.search(user_emb, top_k=top_k)

        candidates = [
            (int(item_id), float(score))
            for item_id, score in zip(item_ids[0], scores[0])
        ]

        return candidates

    def batch_retrieve(self, users_df: pd.DataFrame, top_k: int = 1500):
        """
        Retrieve candidates for multiple users

        Args:
            users_df: DataFrame with user features
            top_k: Number of candidates per user

        Returns:
            results: dict mapping user_id to list of (item_id, score)
        """
        results = {}

        with torch.no_grad():
            for _, user in users_df.iterrows():
                user_features = {
                    'user_id': int(user['user_id']),
                    'age_group': int(user['age_group']),
                    'location': int(user['location']),
                }

                candidates = self.retrieve(user_features, top_k=top_k)
                results[user_features['user_id']] = candidates

        return results
