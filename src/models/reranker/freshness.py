"""Freshness scoring for re-ranking"""

import numpy as np
import pandas as pd


class FreshnessScorer:
    """Compute freshness scores for items"""

    def __init__(self, decay_days: int = 30, freshness_weight: float = 0.2):
        """
        Args:
            decay_days: Number of days for freshness to decay to ~37% (1/e)
            freshness_weight: Weight for freshness in final score
        """
        self.decay_days = decay_days
        self.freshness_weight = freshness_weight

    def compute_freshness_score(self, days_since_launch: int) -> float:
        """
        Compute freshness score using exponential decay

        Score = exp(-days_since_launch / decay_days)

        Args:
            days_since_launch: Number of days since item was launched

        Returns:
            freshness_score: Score between 0 and 1
        """
        freshness_score = np.exp(-days_since_launch / self.decay_days)
        return float(freshness_score)

    def adjust_score_for_freshness(self, item: pd.Series, base_score: float) -> float:
        """
        Adjust item score based on freshness

        Args:
            item: Series with item features including 'days_since_launch'
            base_score: Original relevance score

        Returns:
            adjusted_score: Score adjusted for freshness
        """
        freshness_score = self.compute_freshness_score(item['days_since_launch'])

        adjusted_score = (
            (1 - self.freshness_weight) * base_score +
            self.freshness_weight * freshness_score
        )

        return adjusted_score

    def boost_fresh_items(self, items_df: pd.DataFrame, scores: np.ndarray,
                         boost_factor: float = 1.2) -> np.ndarray:
        """
        Boost scores of fresh items (launched within decay_days)

        Args:
            items_df: DataFrame with item features
            scores: Array of relevance scores
            boost_factor: Multiplicative boost for fresh items

        Returns:
            boosted_scores: Adjusted scores
        """
        is_fresh = items_df['days_since_launch'] <= self.decay_days

        boosted_scores = scores.copy()
        boosted_scores[is_fresh] *= boost_factor

        return boosted_scores
