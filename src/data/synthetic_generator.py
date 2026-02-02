"""Generate synthetic user-item interaction data"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import Tuple


class SyntheticDataGenerator:
    """Generate realistic synthetic recommendation data"""

    def __init__(self, num_users: int = 10000, num_items: int = 100000,
                 num_interactions: int = 1000000, random_seed: int = 42):
        self.num_users = num_users
        self.num_items = num_items
        self.num_interactions = num_interactions
        self.random_seed = random_seed
        np.random.seed(random_seed)

        self.num_categories = 50
        self.num_brands = 500
        self.num_locations = 100

    def generate_users(self) -> pd.DataFrame:
        """Generate synthetic user data"""
        print(f"Generating {self.num_users} users...")

        users = {
            'user_id': np.arange(self.num_users),
            'age': np.random.randint(18, 80, self.num_users),
            'location': np.random.randint(0, self.num_locations, self.num_users),
            'num_purchases': np.random.poisson(5, self.num_users),
            'avg_purchase_value': np.random.gamma(50, 2, self.num_users),
            'last_active_days': np.random.exponential(10, self.num_users).astype(int),
        }

        df = pd.DataFrame(users)
        df['age_group'] = (df['age'] // 10) - 1
        df['age_group'] = df['age_group'].clip(0, 9)

        return df

    def generate_items(self) -> pd.DataFrame:
        """Generate synthetic item data"""
        print(f"Generating {self.num_items} items...")

        category_probs = np.random.dirichlet(np.ones(self.num_categories))
        categories = np.random.choice(
            self.num_categories,
            size=self.num_items,
            p=category_probs
        )

        items = {
            'item_id': np.arange(self.num_items),
            'category': categories,
            'brand': np.random.randint(0, self.num_brands, self.num_items),
            'price': np.random.lognormal(3, 1, self.num_items),
            'popularity': np.random.exponential(10, self.num_items),
            'days_since_launch': np.random.exponential(180, self.num_items).astype(int),
            'avg_rating': np.random.beta(8, 2, self.num_items) * 5,
            'num_reviews': np.random.poisson(20, self.num_items),
        }

        return pd.DataFrame(items)

    def generate_interactions(self, users_df: pd.DataFrame,
                            items_df: pd.DataFrame) -> pd.DataFrame:
        """Generate synthetic user-item interactions with realistic patterns"""
        print(f"Generating {self.num_interactions} interactions...")

        interactions = []
        base_date = datetime.now() - timedelta(days=365)

        user_preferences = np.random.dirichlet(
            np.ones(self.num_categories),
            size=self.num_users
        )

        for _ in range(self.num_interactions):
            user_id = np.random.randint(0, self.num_users)

            user_pref = user_preferences[user_id]

            category_weights = items_df['category'].map(
                lambda c: user_pref[c] if c < len(user_pref) else 0.001
            )
            popularity_boost = 1 + np.log1p(items_df['popularity']) / 10
            freshness_boost = np.exp(-items_df['days_since_launch'] / 180)

            item_probs = category_weights * popularity_boost * (1 + 0.3 * freshness_boost)
            item_probs = item_probs / item_probs.sum()

            item_id = np.random.choice(items_df['item_id'], p=item_probs)

            interaction_types = ['view', 'click', 'purchase']
            interaction_probs = [0.7, 0.25, 0.05]
            interaction_type = np.random.choice(interaction_types, p=interaction_probs)

            label = 1 if interaction_type in ['click', 'purchase'] else 0

            days_offset = np.random.randint(0, 365)
            timestamp = base_date + timedelta(days=days_offset)

            interactions.append({
                'user_id': user_id,
                'item_id': item_id,
                'interaction_type': interaction_type,
                'timestamp': timestamp,
                'label': label
            })

        df = pd.DataFrame(interactions)
        return df.sort_values('timestamp').reset_index(drop=True)

    def generate_negative_samples(self, interactions_df: pd.DataFrame,
                                  items_df: pd.DataFrame,
                                  num_negatives: int = 4) -> pd.DataFrame:
        """Generate negative samples for training"""
        print(f"Generating negative samples (ratio 1:{num_negatives})...")

        positive_interactions = interactions_df[interactions_df['label'] == 1].copy()

        all_item_ids = set(items_df['item_id'])
        negative_samples = []

        for _, row in positive_interactions.iterrows():
            user_id = row['user_id']
            user_items = set(interactions_df[interactions_df['user_id'] == user_id]['item_id'])

            available_items = list(all_item_ids - user_items)
            if len(available_items) < num_negatives:
                available_items = list(all_item_ids)

            neg_items = np.random.choice(available_items, size=num_negatives, replace=False)

            for neg_item in neg_items:
                negative_samples.append({
                    'user_id': user_id,
                    'item_id': neg_item,
                    'interaction_type': 'negative',
                    'timestamp': row['timestamp'],
                    'label': 0
                })

        neg_df = pd.DataFrame(negative_samples)
        combined = pd.concat([interactions_df, neg_df], ignore_index=True)
        return combined.sort_values('timestamp').reset_index(drop=True)

    def save_data(self, output_dir: str = 'data/processed'):
        """Generate and save all synthetic data"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        users_df = self.generate_users()
        items_df = self.generate_items()
        interactions_df = self.generate_interactions(users_df, items_df)

        users_df.to_parquet(output_path / 'users.parquet', index=False)
        print(f"✓ Saved users to {output_path / 'users.parquet'}")

        items_df.to_parquet(output_path / 'items.parquet', index=False)
        print(f"✓ Saved items to {output_path / 'items.parquet'}")

        interactions_df.to_parquet(output_path / 'interactions.parquet', index=False)
        print(f"✓ Saved interactions to {output_path / 'interactions.parquet'}")

        train_interactions = self.generate_negative_samples(interactions_df, items_df)
        train_interactions.to_parquet(output_path / 'train_interactions.parquet', index=False)
        print(f"✓ Saved training interactions to {output_path / 'train_interactions.parquet'}")

        print("\nDataset statistics:")
        print(f"  Users: {len(users_df):,}")
        print(f"  Items: {len(items_df):,}")
        print(f"  Interactions: {len(interactions_df):,}")
        print(f"  Training samples: {len(train_interactions):,}")
        print(f"  Positive samples: {train_interactions['label'].sum():,}")
        print(f"  Negative samples: {(train_interactions['label'] == 0).sum():,}")

        return users_df, items_df, interactions_df, train_interactions
