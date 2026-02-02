# Product Recommendation System

A production-ready three-stage recommendation system built with PyTorch, implementing:

1. **Pre-ranker**: Two-tower model with FAISS for retrieval (millions → 1.5k candidates)
2. **Ranker**: DeepFM model for scoring (1.5k → 150 candidates)
3. **Re-ranker**: Epsilon-greedy multi-armed bandit (150 → top N)

## Architecture

```
User Request
    ↓
┌─────────────────────────────────────┐
│  Stage 1: Pre-ranker (Two-Tower)    │
│  • User embedding                    │
│  • Item embeddings + FAISS           │
│  • Fast ANN search                   │
│  100,000 items → 1,500 candidates    │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  Stage 2: Ranker (DeepFM)            │
│  • Factorization Machine             │
│  • Deep Neural Network               │
│  • Precise scoring                   │
│  1,500 → 150 candidates              │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  Stage 3: Re-ranker (MAB)            │
│  • Epsilon-greedy exploration        │
│  • Diversity optimization            │
│  • Freshness boosting                │
│  150 → 20 final recommendations      │
└─────────────────────────────────────┘
    ↓
Final Recommendations
```

## Project Structure

```
meta/
├── src/
│   ├── config/
│   │   └── model_config.py          # Hyperparameters
│   ├── data/
│   │   ├── schemas.py                # Pydantic models
│   │   ├── synthetic_generator.py   # Data generation
│   │   └── dataset.py                # PyTorch datasets
│   ├── models/
│   │   ├── preranker/
│   │   │   ├── user_tower.py
│   │   │   ├── item_tower.py
│   │   │   └── two_tower.py
│   │   ├── ranker/
│   │   │   ├── fm_layer.py
│   │   │   ├── dnn_layer.py
│   │   │   └── deepfm.py
│   │   └── reranker/
│   │       ├── diversity.py
│   │       ├── freshness.py
│   │       └── multi_armed_bandit.py
│   ├── training/
│   │   ├── preranker_trainer.py
│   │   └── ranker_trainer.py
│   ├── inference/
│   │   ├── preranker_inference.py
│   │   ├── ranker_inference.py
│   │   ├── reranker_inference.py
│   │   └── pipeline.py
│   └── utils/
│       ├── vector_store.py          # FAISS integration
│       └── metrics.py                # Evaluation metrics
├── scripts/
│   ├── generate_data.py             # Generate synthetic data
│   ├── train_preranker.py           # Train two-tower model
│   ├── train_ranker.py              # Train DeepFM model
│   ├── build_faiss_index.py         # Build FAISS index
│   └── demo_pipeline.py             # End-to-end demo
├── data/
│   ├── processed/                   # Generated datasets
│   └── embeddings/                  # Item embeddings
└── models/
    ├── preranker/                   # Two-tower checkpoints
    ├── ranker/                      # DeepFM checkpoints
    └── indexes/                     # FAISS indexes
```

## Installation

```bash
# Install dependencies
uv sync

# Or with pip
pip install torch numpy pandas scikit-learn pydantic faiss-cpu tqdm duckdb
```

## Quick Start

### 1. Generate Synthetic Data

```bash
python scripts/generate_data.py
```

This creates:
- 10,000 users
- 100,000 items
- 1,000,000 interactions

### 2. Train Pre-ranker

```bash
python scripts/train_preranker.py
```

Trains the two-tower model and generates:
- Model checkpoint: `models/preranker/two_tower.pt`
- Item embeddings: `data/embeddings/items.npy`

### 3. Build FAISS Index

```bash
python scripts/build_faiss_index.py
```

Creates: `models/indexes/items.faiss`

### 4. Train Ranker

```bash
python scripts/train_ranker.py
```

Trains DeepFM model:
- Model checkpoint: `models/ranker/deepfm.pt`

### 5. Run Demo

```bash
python scripts/demo_pipeline.py
```

Demonstrates end-to-end recommendations for sample users.

## Usage

```python
from src.inference.pipeline import load_pipeline

# Load pipeline
pipeline = load_pipeline(device='cpu')

# Get recommendations
user_id = 42
recommendations, metadata = pipeline.recommend(
    user_id=user_id,
    n_final=20,
    prerank_k=1500,
    rank_k=150
)

# Print results
for item_id, score in recommendations:
    print(f"Item {item_id}: {score:.4f}")

# Print timing
print(f"Total time: {metadata['total_time_ms']} ms")
```

## Model Details

### Pre-ranker (Two-Tower)

- **Architecture**: Dual neural networks for users and items
- **Embedding dim**: 128
- **Loss**: InfoNCE (contrastive learning)
- **Training**: 10 epochs, batch size 512
- **Inference**: FAISS approximate nearest neighbor search

### Ranker (DeepFM)

- **Architecture**: Factorization Machine + Deep Neural Network
- **FM**: Captures feature interactions
- **DNN**: 256 → 128 → 64 with dropout
- **Loss**: Binary cross-entropy
- **Training**: 5 epochs, batch size 1024

### Re-ranker (Epsilon-Greedy MAB)

- **Strategy**: 90% exploitation, 10% exploration
- **Diversity**: Category and brand diversity scoring
- **Freshness**: Exponential decay (30-day half-life)
- **Online learning**: Updates from user feedback

## Evaluation Metrics

- **Pre-ranker**: Recall@100, Recall@500, Recall@1000
- **Ranker**: AUC, Log-loss, NDCG@k
- **Re-ranker**: Diversity, freshness, catalog coverage

## Configuration

Edit `src/config/model_config.py` to adjust:

```python
PRERANKER_CONFIG = {
    'embedding_dim': 128,
    'hidden_dims': [256, 128],
    'temperature': 0.07,
    'dropout': 0.2,
}

RANKER_CONFIG = {
    'embedding_dim': 16,
    'hidden_dims': [256, 128, 64],
    'dropout': 0.2,
}

RERANKER_CONFIG = {
    'epsilon': 0.1,
    'diversity_weight': 0.3,
    'freshness_weight': 0.2,
}
```

## Performance

On synthetic dataset (100k items):
- **Pre-ranker**: ~20ms (FAISS search)
- **Ranker**: ~50ms (DeepFM inference)
- **Re-ranker**: ~10ms (rule-based)
- **Total**: ~80ms per user

## Key Features

✅ Three-stage funnel optimization
✅ Fast inference with FAISS
✅ Deep learning models (PyTorch)
✅ Diversity and freshness optimization
✅ Exploration-exploitation trade-off
✅ Production-ready code structure
✅ Type hints and documentation
✅ Comprehensive evaluation metrics

## Next Steps

1. **Hyperparameter tuning**: Grid search for optimal parameters
2. **Feature engineering**: Add sequential features, temporal patterns
3. **Online learning**: Implement real-time model updates
4. **A/B testing**: Framework for experimentation
5. **Model serving**: Deploy with FastAPI or TorchServe
6. **Monitoring**: Add logging and performance tracking

## License

MIT
