"""Model configuration and hyperparameters"""

PRERANKER_CONFIG = {
    'embedding_dim': 128,
    'user_features': ['user_id', 'age_group', 'location'],
    'item_features': ['item_id', 'category', 'brand'],
    'hidden_dims': [256, 128],
    'dropout': 0.2,
    'temperature': 0.07,
    'num_users': 10000,
    'num_items': 100000,
    'num_categories': 50,
    'num_brands': 500,
    'num_locations': 100,
    'num_age_groups': 10,
}

RANKER_CONFIG = {
    'embedding_dim': 16,
    'hidden_dims': [256, 128, 64],
    'dropout': 0.2,
    'features': {
        'user_id': 10000,
        'item_id': 100000,
        'category': 50,
        'age_group': 10,
        'location': 100,
        'brand': 500,
    }
}

RERANKER_CONFIG = {
    'epsilon': 0.1,
    'diversity_weight': 0.3,
    'freshness_weight': 0.2,
    'freshness_decay_days': 30,
}

TRAINING_CONFIG = {
    'preranker': {
        'batch_size': 512,
        'epochs': 10,
        'lr': 1e-3,
        'negative_samples': 4,
        'validation_split': 0.1,
    },
    'ranker': {
        'batch_size': 1024,
        'epochs': 5,
        'lr': 1e-3,
        'weight_decay': 1e-5,
        'validation_split': 0.1,
    }
}

DATA_CONFIG = {
    'num_users': 1000,
    'num_items': 10000,
    'num_interactions': 100000,
    'data_dir': 'data/processed',
    'model_dir': 'models',
    'embedding_dir': 'data/embeddings',
}
