"""Script to train the DeepFM ranker model"""

import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.ranker.deepfm import DeepFM
from src.data.dataset import RankerDataset, collate_fn_ranker
from src.training.ranker_trainer import RankerTrainer
from src.config.model_config import RANKER_CONFIG, TRAINING_CONFIG, DATA_CONFIG


def main():
    """Train the DeepFM ranker model"""
    print("=" * 60)
    print("Training DeepFM Ranker Model")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")

    data_dir = Path(DATA_CONFIG['data_dir'])
    interactions_path = data_dir / 'train_interactions.parquet'
    users_path = data_dir / 'users.parquet'
    items_path = data_dir / 'items.parquet'

    print("\nLoading dataset...")
    dataset = RankerDataset(
        interactions_path=str(interactions_path),
        users_path=str(users_path),
        items_path=str(items_path)
    )
    print(f"Dataset size: {len(dataset):,} samples")

    val_size = int(len(dataset) * TRAINING_CONFIG['ranker']['validation_split'])
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    print(f"Train size: {len(train_dataset):,}")
    print(f"Validation size: {len(val_dataset):,}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=TRAINING_CONFIG['ranker']['batch_size'],
        shuffle=True,
        collate_fn=collate_fn_ranker,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=TRAINING_CONFIG['ranker']['batch_size'],
        shuffle=False,
        collate_fn=collate_fn_ranker,
        num_workers=0
    )

    print("\nInitializing model...")
    model = DeepFM(RANKER_CONFIG)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    trainer = RankerTrainer(
        model=model,
        config=TRAINING_CONFIG['ranker'],
        device=device
    )

    print("\nStarting training...")
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=TRAINING_CONFIG['ranker']['epochs'],
        save_dir=Path(DATA_CONFIG['model_dir']) / 'ranker'
    )

    print("\n" + "=" * 60)
    print("Ranker training complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
