"""Epsilon-greedy multi-armed bandit for re-ranking"""

import numpy as np
import pandas as pd
import random
from typing import List, Tuple

from .diversity import DiversityScorer
from .freshness import FreshnessScorer


class EpsilonGreedyReranker:
    """Epsilon-greedy multi-armed bandit re-ranker"""

    def __init__(self, epsilon: float = 0.1, diversity_weight: float = 0.3,
                 freshness_weight: float = 0.2, freshness_decay_days: int = 30):
        """
        Args:
            epsilon: Probability of exploration (0-1)
            diversity_weight: Weight for diversity scoring
            freshness_weight: Weight for freshness scoring
            freshness_decay_days: Days for freshness decay
        """
        self.epsilon = epsilon
        self.diversity_scorer = DiversityScorer(diversity_weight)
        self.freshness_scorer = FreshnessScorer(freshness_decay_days, freshness_weight)

        self.item_stats = {}

    def _explore(self, candidates: pd.DataFrame, selected_items: pd.DataFrame) -> int:
        """
        Exploration: Select item with diversity and freshness bias

        Args:
            candidates: DataFrame of candidate items with scores
            selected_items: DataFrame of already selected items

        Returns:
            selected_index: Index of selected item in candidates
        """
        exploration_scores = []

        for idx, item in candidates.iterrows():
            diversity_score = self.diversity_scorer.compute_category_diversity(
                item, selected_items
            )

            freshness_score = self.freshness_scorer.compute_freshness_score(
                item['days_since_launch']
            )

            exploration_score = 0.5 * diversity_score + 0.5 * freshness_score
            exploration_scores.append(exploration_score)

        exploration_scores = np.array(exploration_scores)
        selected_idx = np.argmax(exploration_scores)

        return candidates.index[selected_idx]

    def _exploit(self, candidates: pd.DataFrame, selected_items: pd.DataFrame) -> int:
        """
        Exploitation: Select highest scored item with diversity adjustment

        Args:
            candidates: DataFrame of candidate items with scores
            selected_items: DataFrame of already selected items

        Returns:
            selected_index: Index of selected item in candidates
        """
        adjusted_scores = []

        for idx, item in candidates.iterrows():
            base_score = item['score']

            diversity_adjusted = self.diversity_scorer.adjust_score_for_diversity(
                item, selected_items, base_score
            )

            final_score = self.freshness_scorer.adjust_score_for_freshness(
                item, diversity_adjusted
            )

            adjusted_scores.append(final_score)

        adjusted_scores = np.array(adjusted_scores)
        selected_idx = np.argmax(adjusted_scores)

        return candidates.index[selected_idx]

    def rerank(self, candidates: List[Tuple[int, float]], items_df: pd.DataFrame,
              n_final: int = 20) -> List[Tuple[int, float]]:
        """
        Re-rank candidates using epsilon-greedy strategy

        Args:
            candidates: list of (item_id, score) tuples from ranker
            items_df: DataFrame with item features (indexed by item_id)
            n_final: Number of final recommendations

        Returns:
            final_recommendations: list of (item_id, score) tuples
        """
        if len(candidates) == 0:
            return []

        n_final = min(n_final, len(candidates))

        item_ids = [c[0] for c in candidates]
        scores = [c[1] for c in candidates]

        candidates_df = items_df.loc[item_ids].copy()
        candidates_df['score'] = scores

        selected_items = pd.DataFrame()
        selected_list = []

        for position in range(n_final):
            if random.random() < self.epsilon:
                selected_idx = self._explore(candidates_df, selected_items)
            else:
                selected_idx = self._exploit(candidates_df, selected_items)

            selected_item = candidates_df.loc[selected_idx]
            selected_list.append((selected_idx, selected_item['score']))

            selected_items = pd.concat([
                selected_items,
                selected_item.to_frame().T
            ], ignore_index=True)

            candidates_df = candidates_df.drop(selected_idx)

            if len(candidates_df) == 0:
                break

        return selected_list

    def update_stats(self, item_id: int, reward: float):
        """
        Update item statistics based on user feedback

        Args:
            item_id: ID of recommended item
            reward: Reward signal (e.g., click=1, no-click=0)
        """
        if item_id not in self.item_stats:
            self.item_stats[item_id] = {'pulls': 0, 'total_reward': 0.0}

        self.item_stats[item_id]['pulls'] += 1
        self.item_stats[item_id]['total_reward'] += reward

    def get_item_avg_reward(self, item_id: int) -> float:
        """Get average reward for an item"""
        if item_id not in self.item_stats or self.item_stats[item_id]['pulls'] == 0:
            return 0.0

        return self.item_stats[item_id]['total_reward'] / self.item_stats[item_id]['pulls']
