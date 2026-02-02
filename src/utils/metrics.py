"""Evaluation metrics for recommendation system"""

import numpy as np
from typing import List, Set
from sklearn.metrics import roc_auc_score, ndcg_score
import pandas as pd


def recall_at_k(ground_truth: Set[int], predictions: List[int], k: int) -> float:
    """
    Compute Recall@k

    Args:
        ground_truth: Set of relevant item IDs
        predictions: List of predicted item IDs
        k: Cutoff position

    Returns:
        recall: Recall@k score
    """
    if len(ground_truth) == 0:
        return 0.0

    predictions_at_k = set(predictions[:k])
    hits = len(ground_truth.intersection(predictions_at_k))

    recall = hits / len(ground_truth)
    return recall


def precision_at_k(ground_truth: Set[int], predictions: List[int], k: int) -> float:
    """
    Compute Precision@k

    Args:
        ground_truth: Set of relevant item IDs
        predictions: List of predicted item IDs
        k: Cutoff position

    Returns:
        precision: Precision@k score
    """
    if k == 0:
        return 0.0

    predictions_at_k = set(predictions[:k])
    hits = len(ground_truth.intersection(predictions_at_k))

    precision = hits / k
    return precision


def ndcg_at_k(ground_truth: Set[int], predictions: List[int], k: int) -> float:
    """
    Compute NDCG@k

    Args:
        ground_truth: Set of relevant item IDs
        predictions: List of predicted item IDs
        k: Cutoff position

    Returns:
        ndcg: NDCG@k score
    """
    if len(ground_truth) == 0:
        return 0.0

    predictions_at_k = predictions[:k]

    relevance = [1 if item in ground_truth else 0 for item in predictions_at_k]

    if sum(relevance) == 0:
        return 0.0

    ideal_relevance = sorted(relevance, reverse=True)

    try:
        ndcg = ndcg_score([ideal_relevance], [relevance])
    except:
        ndcg = 0.0

    return ndcg


def mean_average_precision(ground_truth_list: List[Set[int]],
                          predictions_list: List[List[int]]) -> float:
    """
    Compute Mean Average Precision (MAP)

    Args:
        ground_truth_list: List of ground truth sets
        predictions_list: List of prediction lists

    Returns:
        map_score: MAP score
    """
    aps = []

    for ground_truth, predictions in zip(ground_truth_list, predictions_list):
        if len(ground_truth) == 0:
            continue

        precisions = []
        hits = 0

        for i, pred in enumerate(predictions, 1):
            if pred in ground_truth:
                hits += 1
                precisions.append(hits / i)

        if len(precisions) > 0:
            ap = sum(precisions) / len(ground_truth)
        else:
            ap = 0.0

        aps.append(ap)

    return np.mean(aps) if aps else 0.0


def compute_diversity_metrics(recommendations: List[int],
                              items_df: pd.DataFrame) -> dict:
    """
    Compute diversity metrics for recommendations

    Args:
        recommendations: List of recommended item IDs
        items_df: DataFrame with item features

    Returns:
        metrics: dict of diversity metrics
    """
    if len(recommendations) == 0:
        return {}

    items = items_df.loc[recommendations]

    unique_categories = items['category'].nunique()
    total_categories = len(recommendations)
    category_diversity = unique_categories / total_categories if total_categories > 0 else 0

    unique_brands = items['brand'].nunique()
    brand_diversity = unique_brands / total_categories if total_categories > 0 else 0

    avg_days_since_launch = items['days_since_launch'].mean()

    price_std = items['price'].std()
    price_range = items['price'].max() - items['price'].min()

    metrics = {
        'category_diversity': category_diversity,
        'brand_diversity': brand_diversity,
        'avg_days_since_launch': avg_days_since_launch,
        'price_std': price_std,
        'price_range': price_range,
        'unique_categories': unique_categories,
        'unique_brands': unique_brands,
    }

    return metrics


def compute_coverage(all_recommendations: List[List[int]],
                    total_items: int) -> float:
    """
    Compute catalog coverage

    Args:
        all_recommendations: List of recommendation lists
        total_items: Total number of items in catalog

    Returns:
        coverage: Proportion of items that appear in recommendations
    """
    unique_items = set()
    for recs in all_recommendations:
        unique_items.update(recs)

    coverage = len(unique_items) / total_items if total_items > 0 else 0
    return coverage
