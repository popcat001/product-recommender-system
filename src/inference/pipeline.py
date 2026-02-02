"""End-to-end recommendation pipeline"""

import pandas as pd
from pathlib import Path
from typing import List, Tuple
import time

from .preranker_inference import PrerankerInference
from .ranker_inference import RankerInference
from .reranker_inference import RerankerInference
from ..config.model_config import PRERANKER_CONFIG, RANKER_CONFIG, RERANKER_CONFIG, DATA_CONFIG


class RecommendationPipeline:
    """Complete three-stage recommendation pipeline"""

    def __init__(self, preranker_path: str, ranker_path: str, index_path: str,
                 users_path: str, items_path: str, device: str = 'cpu'):
        """
        Initialize the complete pipeline

        Args:
            preranker_path: Path to two-tower model checkpoint
            ranker_path: Path to DeepFM model checkpoint
            index_path: Path to FAISS index
            users_path: Path to users parquet file
            items_path: Path to items parquet file
            device: Device for inference
        """
        print("=" * 60)
        print("Initializing Recommendation Pipeline")
        print("=" * 60)

        self.device = device

        print("\n[1/3] Loading pre-ranker...")
        self.preranker = PrerankerInference(
            model_path=preranker_path,
            index_path=index_path,
            config=PRERANKER_CONFIG,
            device=device
        )

        print("\n[2/3] Loading ranker...")
        self.ranker = RankerInference(
            model_path=ranker_path,
            config=RANKER_CONFIG,
            device=device
        )

        print("\n[3/3] Loading re-ranker...")
        self.reranker = RerankerInference(config=RERANKER_CONFIG)

        print("\nLoading data...")
        self.users_df = pd.read_parquet(users_path)
        self.users_df.set_index('user_id', inplace=True)

        self.items_df = pd.read_parquet(items_path)
        self.items_df.set_index('item_id', inplace=True)

        print(f"✓ Loaded {len(self.users_df):,} users")
        print(f"✓ Loaded {len(self.items_df):,} items")

        print("\n" + "=" * 60)
        print("Pipeline initialized successfully!")
        print("=" * 60)

    def recommend(self, user_id: int, n_final: int = 20,
                 prerank_k: int = 1500, rank_k: int = 150) -> List[Tuple[int, float]]:
        """
        Generate recommendations for a user

        Args:
            user_id: User ID
            n_final: Number of final recommendations
            prerank_k: Number of candidates from pre-ranker
            rank_k: Number of candidates from ranker

        Returns:
            recommendations: list of (item_id, score) tuples
        """
        if user_id not in self.users_df.index:
            return []

        user = self.users_df.loc[user_id]
        user_features = {
            'user_id': int(user_id),
            'age_group': int(user['age_group']),
            'location': int(user['location']),
        }

        start_time = time.time()

        candidates_prerank = self.preranker.retrieve(user_features, top_k=prerank_k)
        prerank_time = time.time() - start_time

        start_time = time.time()
        candidates_rank = self.ranker.rank(
            user_features, candidates_prerank, self.items_df, top_k=rank_k
        )
        rank_time = time.time() - start_time

        start_time = time.time()
        final_recommendations = self.reranker.rerank(
            candidates_rank, self.items_df, n_final=n_final
        )
        rerank_time = time.time() - start_time

        total_time = prerank_time + rank_time + rerank_time

        metadata = {
            'prerank_candidates': len(candidates_prerank),
            'rank_candidates': len(candidates_rank),
            'final_recommendations': len(final_recommendations),
            'prerank_time_ms': f"{prerank_time * 1000:.2f}",
            'rank_time_ms': f"{rank_time * 1000:.2f}",
            'rerank_time_ms': f"{rerank_time * 1000:.2f}",
            'total_time_ms': f"{total_time * 1000:.2f}",
        }

        return final_recommendations, metadata

    def get_item_details(self, item_id: int) -> dict:
        """Get detailed information for an item"""
        if item_id not in self.items_df.index:
            return {}

        item = self.items_df.loc[item_id]
        return {
            'item_id': int(item_id),
            'category': int(item['category']),
            'brand': int(item['brand']),
            'price': float(item['price']),
            'popularity': float(item['popularity']),
            'days_since_launch': int(item['days_since_launch']),
            'avg_rating': float(item['avg_rating']),
        }


def load_pipeline(device: str = 'cpu') -> RecommendationPipeline:
    """
    Load the complete pipeline with default paths

    Args:
        device: Device for inference

    Returns:
        pipeline: RecommendationPipeline instance
    """
    base_dir = Path('.')
    model_dir = base_dir / DATA_CONFIG['model_dir']
    data_dir = base_dir / DATA_CONFIG['data_dir']
    embedding_dir = base_dir / DATA_CONFIG['embedding_dir']

    preranker_path = model_dir / 'preranker' / 'two_tower.pt'
    ranker_path = model_dir / 'ranker' / 'deepfm.pt'
    index_path = model_dir / 'indexes' / 'items.faiss'
    users_path = data_dir / 'users.parquet'
    items_path = data_dir / 'items.parquet'

    pipeline = RecommendationPipeline(
        preranker_path=str(preranker_path),
        ranker_path=str(ranker_path),
        index_path=str(index_path),
        users_path=str(users_path),
        items_path=str(items_path),
        device=device
    )

    return pipeline
