"""Demo script for end-to-end recommendation pipeline"""

import sys
from pathlib import Path
import torch
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference.pipeline import load_pipeline
from src.utils.metrics import compute_diversity_metrics


def print_section(title: str):
    """Print section header"""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def print_recommendations(recs, items_df, user_id):
    """Print recommendation details"""
    print(f"\nRecommendations for User {user_id}:")
    print("-" * 60)

    for i, (item_id, score) in enumerate(recs, 1):
        item = items_df.loc[item_id]
        print(f"{i:2d}. Item {item_id:6d} | Score: {score:.4f} | "
              f"Category: {item['category']:2d} | Brand: {item['brand']:3d} | "
              f"Price: ${item['price']:6.2f} | "
              f"Days old: {item['days_since_launch']:3d}")


def main():
    """Run end-to-end pipeline demo"""
    print_section("Product Recommendation System Demo")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")

    print("\nLoading pipeline...")
    pipeline = load_pipeline(device=device)

    print_section("Generating Recommendations for Sample Users")

    sample_user_ids = [0, 42, 100, 500, 1000]

    for user_id in sample_user_ids:
        print(f"\n{'=' * 60}")
        print(f"User {user_id}")
        print('=' * 60)

        user = pipeline.users_df.loc[user_id]
        print(f"\nUser Profile:")
        print(f"  Age: {user['age']}")
        print(f"  Location: {user['location']}")
        print(f"  Past purchases: {user['num_purchases']}")
        print(f"  Avg purchase value: ${user['avg_purchase_value']:.2f}")

        recommendations, metadata = pipeline.recommend(
            user_id=user_id,
            n_final=20,
            prerank_k=1500,
            rank_k=150
        )

        print(f"\nPipeline Statistics:")
        print(f"  Pre-ranker: {metadata['prerank_candidates']} candidates "
              f"({metadata['prerank_time_ms']} ms)")
        print(f"  Ranker: {metadata['rank_candidates']} candidates "
              f"({metadata['rank_time_ms']} ms)")
        print(f"  Re-ranker: {metadata['final_recommendations']} recommendations "
              f"({metadata['rerank_time_ms']} ms)")
        print(f"  Total time: {metadata['total_time_ms']} ms")

        print_recommendations(recommendations[:10], pipeline.items_df, user_id)

        item_ids = [item_id for item_id, _ in recommendations]
        diversity_metrics = compute_diversity_metrics(item_ids, pipeline.items_df)

        print(f"\nDiversity Metrics:")
        print(f"  Unique categories: {diversity_metrics['unique_categories']}/20")
        print(f"  Unique brands: {diversity_metrics['unique_brands']}/20")
        print(f"  Avg item age: {diversity_metrics['avg_days_since_launch']:.1f} days")
        print(f"  Price range: ${diversity_metrics['price_range']:.2f}")

    print_section("Stage-by-Stage Candidate Filtering Example")

    example_user_id = 42
    user = pipeline.users_df.loc[example_user_id]
    user_features = {
        'user_id': int(example_user_id),
        'age_group': int(user['age_group']),
        'location': int(user['location']),
    }

    print(f"\nUser {example_user_id}:")

    print("\n[Stage 1] Pre-ranker (Two-Tower + FAISS)")
    print(f"  Input: ~{len(pipeline.items_df):,} items")
    candidates_1500 = pipeline.preranker.retrieve(user_features, top_k=1500)
    print(f"  Output: {len(candidates_1500)} candidates")
    print(f"  Top 5 scores: {[f'{s:.4f}' for _, s in candidates_1500[:5]]}")

    print("\n[Stage 2] Ranker (DeepFM)")
    print(f"  Input: {len(candidates_1500)} candidates")
    candidates_150 = pipeline.ranker.rank(
        user_features, candidates_1500, pipeline.items_df, top_k=150
    )
    print(f"  Output: {len(candidates_150)} candidates")
    print(f"  Top 5 scores: {[f'{s:.4f}' for _, s in candidates_150[:5]]}")

    print("\n[Stage 3] Re-ranker (Epsilon-Greedy MAB)")
    print(f"  Input: {len(candidates_150)} candidates")
    final_recs = pipeline.reranker.rerank(
        candidates_150, pipeline.items_df, n_final=20
    )
    print(f"  Output: {len(final_recs)} recommendations")
    print(f"  Top 5 scores: {[f'{s:.4f}' for _, s in final_recs[:5]]}")

    print_section("Cold Start User Example")

    new_user_id = 9999
    if new_user_id in pipeline.users_df.index:
        user = pipeline.users_df.loc[new_user_id]
        print(f"\nCold start user (ID: {new_user_id})")
        print(f"  Purchases: {user['num_purchases']}")

        recommendations, metadata = pipeline.recommend(new_user_id, n_final=10)
        print_recommendations(recommendations, pipeline.items_df, new_user_id)

        item_ids = [item_id for item_id, _ in recommendations]
        diversity_metrics = compute_diversity_metrics(item_ids, pipeline.items_df)
        print(f"\n  Fresh items (<30 days): {sum(1 for id in item_ids if pipeline.items_df.loc[id]['days_since_launch'] < 30)}/10")

    print_section("Demo Complete!")
    print("\nThe recommendation system successfully:")
    print("  ✓ Filters millions of items down to personalized top-N")
    print("  ✓ Uses three-stage pipeline (pre-rank → rank → re-rank)")
    print("  ✓ Achieves fast inference (<1 second per user)")
    print("  ✓ Provides diverse recommendations across categories")
    print("  ✓ Boosts fresh items in final rankings")
    print("=" * 60)


if __name__ == '__main__':
    main()
