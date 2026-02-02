"""Script to train the two-tower pre-ranker model"""

import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader, random_split
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.preranker.two_tower import TwoTowerModel
from src.data.dataset import TwoTowerDataset, collate_fn_two_tower
from src.training.preranker_trainer import PrerankerTrainer
from src.config.model_config import PRERANKER_CONFIG, TRAINING_CONFIG, DATA_CONFIG


def main():
    """Train the two-tower pre-ranker model"""
    print("=" * 60)
    print("Training Two-Tower Pre-Ranker Model")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")

    data_dir = Path(DATA_CONFIG['data_dir'])
    interactions_path = data_dir / 'train_interactions.parquet'
    users_path = data_dir / 'users.parquet'
    items_path = data_dir / 'items.parquet'

    print("\nLoading dataset...")
    dataset = TwoTowerDataset(
        interactions_path=str(interactions_path),
        users_path=str(users_path),
        items_path=str(items_path),
        num_negatives=TRAINING_CONFIG['preranker']['negative_samples']
    )
    print(f"Dataset size: {len(dataset):,} samples")

    val_size = int(len(dataset) * TRAINING_CONFIG['preranker']['validation_split'])
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    print(f"Train size: {len(train_dataset):,}")
    print(f"Validation size: {len(val_dataset):,}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=TRAINING_CONFIG['preranker']['batch_size'],
        shuffle=True,
        collate_fn=collate_fn_two_tower,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=TRAINING_CONFIG['preranker']['batch_size'],
        shuffle=False,
        collate_fn=collate_fn_two_tower,
        num_workers=0
    )

    print("\nInitializing model...")
    model = TwoTowerModel(PRERANKER_CONFIG)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    trainer = PrerankerTrainer(
        model=model,
        config=TRAINING_CONFIG['preranker'],
        device=device
    )

    print("\nStarting training...")
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=TRAINING_CONFIG['preranker']['epochs'],
        save_dir=Path(DATA_CONFIG['model_dir']) / 'preranker'
    )

    print("\nComputing item embeddings...")
    items_df = pd.read_parquet(items_path)
    items_df.set_index('item_id', inplace=True)

    item_embeddings = trainer.compute_item_embeddings(items_df)

    embedding_dir = Path(DATA_CONFIG['embedding_dir'])
    embedding_dir.mkdir(parents=True, exist_ok=True)
    embedding_path = embedding_dir / 'items.npy'
    np.save(embedding_path, item_embeddings)
    print(f"✓ Saved item embeddings to {embedding_path}")
    print(f"  Shape: {item_embeddings.shape}")

    print("\n" + "=" * 60)
    print("Pre-ranker training complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
