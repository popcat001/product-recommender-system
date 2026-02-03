# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A production-ready three-stage product recommendation system that filters millions of items down to personalized top-N recommendations:

1. **Pre-ranker** (Two-Tower + FAISS): 100k items → 1.5k candidates (~20ms)
2. **Ranker** (DeepFM): 1.5k → 150 candidates (~50ms)
3. **Re-ranker** (Epsilon-greedy MAB): 150 → top N final recommendations (~10ms)

## Common Commands

### Setup
```bash
# Install dependencies (using uv)
uv sync

# Or with pip
pip install torch numpy pandas scikit-learn pydantic faiss-cpu tqdm duckdb pyarrow
```

### Data Generation
```bash
# Generate synthetic dataset (1k users, 10k items, 100k interactions)
python scripts/generate_data.py
```

### Training Pipeline
```bash
# Full pipeline (runs all steps sequentially)
python scripts/run_all.py

# Individual training steps:
python scripts/train_preranker.py    # Train two-tower model (10 epochs)
python scripts/build_faiss_index.py  # Build FAISS index from embeddings
python scripts/train_ranker.py       # Train DeepFM model (5 epochs)
```

### Validation & Demo
```bash
# Quick validation of all components
python scripts/quick_test.py

# Full end-to-end demo with sample users
python scripts/demo_pipeline.py
```

## Architecture Details

### Three-Stage Funnel Design

**Stage 1: Pre-ranker (Two-Tower Model)**
- Location: `src/models/preranker/`
- User tower and item tower each produce 128-d embeddings
- Loss function: InfoNCE (contrastive learning) with temperature=0.07
- Inference: FAISS approximate nearest neighbor search for fast retrieval
- Output: Item embeddings saved to `data/embeddings/items.npy`
- Model checkpoint: `models/preranker/two_tower.pt`

**Stage 2: Ranker (DeepFM)**
- Location: `src/models/ranker/`
- Combines Factorization Machine (pairwise interactions) + DNN (256→128→64)
- Loss: Binary cross-entropy for click prediction
- Training uses negative sampling (1:4 ratio)
- Model checkpoint: `models/ranker/deepfm.pt`

**Stage 3: Re-ranker (Multi-Armed Bandit)**
- Location: `src/models/reranker/`
- Epsilon-greedy strategy: 90% exploitation, 10% exploration
- Diversity scoring: Category and brand distribution via MMR algorithm
- Freshness scoring: Exponential decay with 30-day half-life
- No training required (rule-based with online learning capability)

### Key Design Patterns

**Configuration Management**
- All hyperparameters centralized in `src/config/model_config.py`
- Separate configs for PRERANKER_CONFIG, RANKER_CONFIG, RERANKER_CONFIG, TRAINING_CONFIG
- When modifying model architecture, update the relevant config dictionary

**Data Flow**
1. Raw data → `src/data/synthetic_generator.py` → Parquet files in `data/processed/`
2. Training datasets → `src/data/dataset.py` (PyTorchDataset classes)
3. Data schemas defined in `src/data/schemas.py` using Pydantic

**Training Pattern**
- Trainers in `src/training/` handle training loops with validation
- Each trainer saves checkpoints and logs metrics
- Negative sampling handled in dataset classes, not trainers

**Inference Pattern**
- Each stage has its own inference module in `src/inference/`
- `src/inference/pipeline.py` orchestrates all three stages
- Pipeline returns (recommendations, metadata) where metadata includes timing

**Vector Store**
- `src/utils/vector_store.py` wraps FAISS index operations
- Index stored as `models/indexes/items.faiss`
- Supports building, saving, loading, and searching

### Model Parameter Counts
- Two-Tower: ~14M parameters (mainly embedding tables)
- DeepFM: ~1.8M parameters

### Important Files to Know

**Configuration**
- `src/config/model_config.py`: All hyperparameters and feature dimensions

**Core Models**
- `src/models/preranker/two_tower.py`: Two-tower architecture with InfoNCE loss
- `src/models/ranker/deepfm.py`: DeepFM combining FM + DNN
- `src/models/reranker/multi_armed_bandit.py`: Epsilon-greedy with diversity/freshness

**Training Entry Points**
- `scripts/train_preranker.py`: Trains user/item towers
- `scripts/train_ranker.py`: Trains DeepFM for scoring

**Inference Entry Point**
- `src/inference/pipeline.py`: End-to-end recommendation pipeline

### Model Checkpoints & Artifacts

After training, expect these files:
```
models/
├── preranker/
│   └── two_tower.pt          # Two-tower model weights
├── ranker/
│   └── deepfm.pt            # DeepFM model weights
└── indexes/
    └── items.faiss          # FAISS index for fast search

data/
└── embeddings/
    └── items.npy            # Pre-computed item embeddings (128-d)
```

## Configuration Guidelines

### Scaling the System

**For larger datasets:**
- Update `DATA_CONFIG['num_users']`, `num_items`, `num_interactions` in model_config.py
- Adjust `PRERANKER_CONFIG['num_users']`, `num_items`, etc. to match
- Increase `RANKER_CONFIG['features']` vocabulary sizes accordingly

**For better quality (at cost of speed):**
- Increase `embedding_dim` in PRERANKER_CONFIG (128 → 256)
- Add more hidden layers in `hidden_dims`
- Increase training epochs

**For faster inference:**
- Reduce candidates at each stage (prerank_k, rank_k parameters)
- Use smaller embedding dimensions
- Use GPU for ranker inference

### Feature Engineering

**User features** (defined in schemas.py):
- Categorical: user_id, age_group, location
- Numerical: age, num_purchases, avg_purchase_value, last_active_days

**Item features**:
- Categorical: item_id, category, brand
- Numerical: price, popularity, days_since_launch, avg_rating, num_reviews

To add new features:
1. Update `src/data/schemas.py` (User, Item, or Interaction models)
2. Update `src/data/synthetic_generator.py` to generate the feature
3. Update `src/config/model_config.py` to include feature in model configs
4. Modify tower architectures if needed for numerical vs categorical handling

## Evaluation Metrics

Located in `src/utils/metrics.py`:
- **Pre-ranker**: Recall@k (measures retrieval coverage)
- **Ranker**: AUC, log-loss, NDCG@k (measures ranking quality)
- **Re-ranker**: Diversity (unique categories), freshness (new items), catalog coverage

## Development Workflow

1. Make changes to model architecture or config
2. Run `python scripts/quick_test.py` to validate changes don't break instantiation
3. Train with relevant script (train_preranker.py or train_ranker.py)
4. Test end-to-end with `python scripts/demo_pipeline.py`

## PyTorch Model Conventions

- All models inherit from `torch.nn.Module`
- Models expect PyTorch tensors (not numpy arrays)
- Device handling: Models support `.to(device)` for CPU/GPU
- Batch processing: All models handle batched inputs (first dimension is batch)
