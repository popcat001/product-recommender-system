"""Diversity scoring for re-ranking"""

import numpy as np
from typing import List, Set
import pandas as pd


class DiversityScorer:
    """Compute diversity scores for candidate items"""

    def __init__(self, diversity_weight: float = 0.3):
        self.diversity_weight = diversity_weight

    def compute_category_diversity(self, candidate_item: pd.Series,
                                   selected_items: pd.DataFrame) -> float:
        """
        Compute category diversity score

        Args:
            candidate_item: Series with item features
            selected_items: DataFrame of already selected items

        Returns:
            diversity_score: Higher score = more diverse
        """
        if len(selected_items) == 0:
            return 1.0

        candidate_category = candidate_item['category']
        selected_categories = selected_items['category'].values

        is_different = (selected_categories != candidate_category).astype(int)
        diversity_score = is_different.mean()

        return diversity_score

    def compute_mmr_score(self, candidate_item: pd.Series,
                         selected_items: pd.DataFrame,
                         relevance_score: float,
                         lambda_param: float = 0.5) -> float:
        """
        Maximal Marginal Relevance (MMR) score

        MMR = λ * Relevance - (1-λ) * max(Similarity to selected items)

        Args:
            candidate_item: Series with item features
            selected_items: DataFrame of already selected items
            relevance_score: Relevance score from ranker
            lambda_param: Balance between relevance and diversity (0-1)

        Returns:
            mmr_score: Combined relevance and diversity score
        """
        if len(selected_items) == 0:
            return relevance_score

        category_similarity = (
            selected_items['category'] == candidate_item['category']
        ).astype(float)

        brand_similarity = (
            selected_items['brand'] == candidate_item['brand']
        ).astype(float)

        price_diff = np.abs(
            selected_items['price'] - candidate_item['price']
        ) / (selected_items['price'] + candidate_item['price'] + 1e-6)
        price_similarity = 1 - np.clip(price_diff, 0, 1)

        similarity = (
            0.5 * category_similarity +
            0.3 * brand_similarity +
            0.2 * price_similarity
        )

        max_similarity = similarity.max()

        mmr_score = lambda_param * relevance_score - (1 - lambda_param) * max_similarity

        return float(mmr_score)

    def adjust_score_for_diversity(self, candidate_item: pd.Series,
                                   selected_items: pd.DataFrame,
                                   base_score: float) -> float:
        """
        Adjust item score based on diversity

        Args:
            candidate_item: Series with item features
            selected_items: DataFrame of already selected items
            base_score: Original relevance score

        Returns:
            adjusted_score: Score adjusted for diversity
        """
        if len(selected_items) == 0:
            return base_score

        diversity_score = self.compute_category_diversity(
            candidate_item, selected_items
        )

        adjusted_score = (
            (1 - self.diversity_weight) * base_score +
            self.diversity_weight * diversity_score
        )

        return adjusted_score
