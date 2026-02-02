"""Training script for DeepFM ranker model"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path
from sklearn.metrics import roc_auc_score
import numpy as np

from ..models.ranker.deepfm import DeepFM


class RankerTrainer:
    """Trainer for DeepFM ranking model"""

    def __init__(self, model: DeepFM, config: dict, device: str = 'cpu'):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config['lr'],
            weight_decay=config.get('weight_decay', 0)
        )
        self.criterion = nn.BCELoss()

    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0

        progress_bar = tqdm(train_loader, desc='Training')

        for features, labels in progress_bar:
            features = {k: v.to(self.device) for k, v in features.items()}
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            predictions = self.model(features)

            loss = self.criterion(predictions, labels)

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
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for features, labels in val_loader:
                features = {k: v.to(self.device) for k, v in features.items()}
                labels = labels.to(self.device)

                predictions = self.model(features)

                loss = self.criterion(predictions, labels)

                total_loss += loss.item()
                num_batches += 1

                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / num_batches

        try:
            auc = roc_auc_score(all_labels, all_predictions)
        except:
            auc = 0.5

        return avg_loss, auc

    def train(self, train_loader, val_loader, num_epochs: int, save_dir: str):
        """Full training loop"""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        best_val_auc = 0.0

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")

            train_loss = self.train_epoch(train_loader)
            val_loss, val_auc = self.validate(val_loader)

            print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}")

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                model_path = save_path / 'deepfm.pt'
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'epoch': epoch,
                    'val_loss': val_loss,
                    'val_auc': val_auc,
                }, model_path)
                print(f"✓ Saved best model to {model_path}")

        print(f"\nTraining complete! Best validation AUC: {best_val_auc:.4f}")
