"""Inference for re-ranker"""

import pandas as pd
from typing import List, Tuple

from ..models.reranker.multi_armed_bandit import EpsilonGreedyReranker


class RerankerInference:
    """Re-ranker inference wrapper"""

    def __init__(self, config: dict):
        self.reranker = EpsilonGreedyReranker(
            epsilon=config['epsilon'],
            diversity_weight=config['diversity_weight'],
            freshness_weight=config['freshness_weight'],
            freshness_decay_days=config['freshness_decay_days']
        )
        print("✓ Re-ranker initialized")

    def rerank(self, candidates: List[Tuple[int, float]], items_df: pd.DataFrame,
              n_final: int = 20) -> List[Tuple[int, float]]:
        """
        Re-rank candidates

        Args:
            candidates: list of (item_id, score) tuples
            items_df: DataFrame with item features
            n_final: Number of final recommendations

        Returns:
            final_recommendations: list of (item_id, score) tuples
        """
        return self.reranker.rerank(candidates, items_df, n_final)

    def update_feedback(self, item_id: int, reward: float):
        """Update item statistics with user feedback"""
        self.reranker.update_stats(item_id, reward)
