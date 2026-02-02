"""Training script for two-tower pre-ranker model"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import numpy as np
from pathlib import Path

from ..models.preranker.two_tower import TwoTowerModel
from ..data.dataset import TwoTowerDataset, collate_fn_two_tower


class PrerankerTrainer:
    """Trainer for two-tower retrieval model"""

    def __init__(self, model: TwoTowerModel, config: dict, device: str = 'cpu'):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.optimizer = optim.Adam(model.parameters(), lr=config['lr'])

    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0

        progress_bar = tqdm(train_loader, desc='Training')

        for user_features, pos_item_features, neg_item_features in progress_bar:
            user_features = {k: v.to(self.device) for k, v in user_features.items()}
            pos_item_features = {k: v.to(self.device) for k, v in pos_item_features.items()}
            neg_item_features = {k: v.to(self.device) for k, v in neg_item_features.items()}

            self.optimizer.zero_grad()

            user_emb, pos_item_emb = self.model(user_features, pos_item_features)

            batch_size = user_emb.size(0)
            num_negatives = neg_item_features['item_id'].size(1)

            neg_item_features_flat = {
                k: v.view(batch_size * num_negatives) if k == 'item_id' or k == 'category' or k == 'brand'
                else v.view(batch_size * num_negatives)
                for k, v in neg_item_features.items()
            }

            neg_item_emb_flat = self.model.item_tower(
                neg_item_features_flat['item_id'],
                neg_item_features_flat['category'],
                neg_item_features_flat['brand'],
                neg_item_features_flat['price'],
                neg_item_features_flat['popularity']
            )

            neg_item_emb = neg_item_emb_flat.view(batch_size, num_negatives, -1)

            loss = self.model.compute_loss(user_emb, pos_item_emb, neg_item_emb)

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        return total_loss / num_batches

    def validate(self, val_loader):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for user_features, pos_item_features, neg_item_features in val_loader:
                user_features = {k: v.to(self.device) for k, v in user_features.items()}
                pos_item_features = {k: v.to(self.device) for k, v in pos_item_features.items()}
                neg_item_features = {k: v.to(self.device) for k, v in neg_item_features.items()}

                user_emb, pos_item_emb = self.model(user_features, pos_item_features)

                batch_size = user_emb.size(0)
                num_negatives = neg_item_features['item_id'].size(1)

                neg_item_features_flat = {
                    k: v.view(batch_size * num_negatives) if k == 'item_id' or k == 'category' or k == 'brand'
                    else v.view(batch_size * num_negatives)
                    for k, v in neg_item_features.items()
                }

                neg_item_emb_flat = self.model.item_tower(
                    neg_item_features_flat['item_id'],
                    neg_item_features_flat['category'],
                    neg_item_features_flat['brand'],
                    neg_item_features_flat['price'],
                    neg_item_features_flat['popularity']
                )

                neg_item_emb = neg_item_emb_flat.view(batch_size, num_negatives, -1)

                loss = self.model.compute_loss(user_emb, pos_item_emb, neg_item_emb)

                total_loss += loss.item()
                num_batches += 1

        return total_loss / num_batches

    def train(self, train_loader, val_loader, num_epochs: int, save_dir: str):
        """Full training loop"""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        best_val_loss = float('inf')

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")

            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)

            print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                model_path = save_path / 'two_tower.pt'
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'epoch': epoch,
                    'val_loss': val_loss,
                }, model_path)
                print(f"✓ Saved best model to {model_path}")

        print(f"\nTraining complete! Best validation loss: {best_val_loss:.4f}")

    def compute_item_embeddings(self, items_df, batch_size: int = 1024):
        """Compute embeddings for all items"""
        self.model.eval()
        all_embeddings = []

        with torch.no_grad():
            for i in range(0, len(items_df), batch_size):
                batch = items_df.iloc[i:i + batch_size]

                item_features = {
                    'item_id': torch.tensor(batch.index.values, dtype=torch.long).to(self.device),
                    'category': torch.tensor(batch['category'].values, dtype=torch.long).to(self.device),
                    'brand': torch.tensor(batch['brand'].values, dtype=torch.long).to(self.device),
                    'price': torch.tensor(batch['price'].values, dtype=torch.float32).to(self.device),
                    'popularity': torch.tensor(batch['popularity'].values, dtype=torch.float32).to(self.device),
                }

                item_emb = self.model.item_tower(
                    item_features['item_id'],
                    item_features['category'],
                    item_features['brand'],
                    item_features['price'],
                    item_features['popularity']
                )

                all_embeddings.append(item_emb.cpu().numpy())

        return np.vstack(all_embeddings)
