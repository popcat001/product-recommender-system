"""Quick test script to verify the implementation"""

import sys
from pathlib import Path
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.preranker.two_tower import TwoTowerModel
from src.models.ranker.deepfm import DeepFM
from src.models.reranker.multi_armed_bandit import EpsilonGreedyReranker
from src.config.model_config import PRERANKER_CONFIG, RANKER_CONFIG, RERANKER_CONFIG


def test_data_loading():
    """Test that data files were generated correctly"""
    print("\n" + "=" * 60)
    print("Testing Data Loading")
    print("=" * 60)

    data_dir = Path('data/processed')

    users_df = pd.read_parquet(data_dir / 'users.parquet')
    items_df = pd.read_parquet(data_dir / 'items.parquet')
    interactions_df = pd.read_parquet(data_dir / 'interactions.parquet')
    train_df = pd.read_parquet(data_dir / 'train_interactions.parquet')

    print(f"\n✓ Users: {len(users_df):,} rows")
    print(f"  Columns: {list(users_df.columns)}")

    print(f"\n✓ Items: {len(items_df):,} rows")
    print(f"  Columns: {list(items_df.columns)}")

    print(f"\n✓ Interactions: {len(interactions_df):,} rows")
    print(f"  Positive samples: {(interactions_df['label'] == 1).sum():,}")

    print(f"\n✓ Training data: {len(train_df):,} rows")
    print(f"  Positive samples: {(train_df['label'] == 1).sum():,}")
    print(f"  Negative samples: {(train_df['label'] == 0).sum():,}")


def test_models():
    """Test that models can be instantiated"""
    print("\n" + "=" * 60)
    print("Testing Model Instantiation")
    print("=" * 60)

    print("\n[1/3] Testing Two-Tower Model...")
    preranker = TwoTowerModel(PRERANKER_CONFIG)
    total_params = sum(p.numel() for p in preranker.parameters())
    print(f"✓ Two-Tower model created")
    print(f"  Parameters: {total_params:,}")

    print("\n[2/3] Testing DeepFM Model...")
    ranker = DeepFM(RANKER_CONFIG)
    total_params = sum(p.numel() for p in ranker.parameters())
    print(f"✓ DeepFM model created")
    print(f"  Parameters: {total_params:,}")

    print("\n[3/3] Testing Re-ranker...")
    reranker = EpsilonGreedyReranker()
    print(f"✓ Epsilon-Greedy Re-ranker created")
    print(f"  Epsilon: {reranker.epsilon}")


def test_forward_pass():
    """Test forward pass through models"""
    print("\n" + "=" * 60)
    print("Testing Forward Pass")
    print("=" * 60)

    batch_size = 4

    print("\n[1/2] Testing Two-Tower forward pass...")
    preranker = TwoTowerModel(PRERANKER_CONFIG)
    preranker.eval()

    user_features = {
        'user_id': torch.randint(0, 1000, (batch_size,)),
        'age_group': torch.randint(0, 10, (batch_size,)),
        'location': torch.randint(0, 100, (batch_size,)),
    }

    item_features = {
        'item_id': torch.randint(0, 10000, (batch_size,)),
        'category': torch.randint(0, 50, (batch_size,)),
        'brand': torch.randint(0, 500, (batch_size,)),
        'price': torch.rand(batch_size) * 100,
        'popularity': torch.rand(batch_size) * 10,
    }

    with torch.no_grad():
        user_emb, item_emb = preranker(user_features, item_features)

    print(f"✓ Forward pass successful")
    print(f"  User embedding shape: {user_emb.shape}")
    print(f"  Item embedding shape: {item_emb.shape}")

    print("\n[2/2] Testing DeepFM forward pass...")
    ranker = DeepFM(RANKER_CONFIG)
    ranker.eval()

    combined_features = {**user_features, **item_features}

    with torch.no_grad():
        scores = ranker(combined_features)

    print(f"✓ Forward pass successful")
    print(f"  Output shape: {scores.shape}")
    print(f"  Score range: [{scores.min():.4f}, {scores.max():.4f}]")


def main():
    """Run all tests"""
    print("=" * 60)
    print("QUICK TEST SUITE")
    print("=" * 60)

    try:
        test_data_loading()
        test_models()
        test_forward_pass()

        print("\n" + "=" * 60)
        print("ALL TESTS PASSED ✓")
        print("=" * 60)
        print("\nYou can now proceed with training:")
        print("  1. python scripts/train_preranker.py")
        print("  2. python scripts/build_faiss_index.py")
        print("  3. python scripts/train_ranker.py")
        print("  4. python scripts/demo_pipeline.py")

    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
