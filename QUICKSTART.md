# Quick Start Guide

This guide will help you get the recommendation system up and running in minutes.

## Prerequisites

- Python 3.11+
- uv (or pip)
- ~2GB disk space
- ~4GB RAM

## Installation

```bash
# Install dependencies
uv sync

# Or with pip
pip install torch numpy pandas scikit-learn pydantic faiss-cpu tqdm pyarrow
```

## Step-by-Step Guide

### Step 0: Validate Setup

```bash
python scripts/validate_setup.py
```

This will check that all dependencies and files are in place.

### Step 1: Generate Synthetic Data (✅ DONE)

```bash
python scripts/generate_data.py
```

**Status:** ✅ Already completed
**Output:**
- `data/processed/users.parquet` - 1,000 users
- `data/processed/items.parquet` - 10,000 items
- `data/processed/interactions.parquet` - 100,000 interactions
- `data/processed/train_interactions.parquet` - 219,364 training samples

### Step 2: Train Pre-ranker (⏳ Next)

```bash
python scripts/train_preranker.py
```

**Duration:** ~10-20 minutes on CPU
**What it does:**
- Trains the two-tower model (10 epochs)
- Computes embeddings for all items
- Saves checkpoint to `models/preranker/two_tower.pt`
- Saves embeddings to `data/embeddings/items.npy`

**Expected output:**
```
Epoch 1/10
Train Loss: 5.2341 | Val Loss: 4.8923
✓ Saved best model

Epoch 2/10
Train Loss: 4.7632 | Val Loss: 4.6541
✓ Saved best model
...
```

### Step 3: Build FAISS Index

```bash
python scripts/build_faiss_index.py
```

**Duration:** <1 minute
**What it does:**
- Loads item embeddings
- Builds FAISS index for fast similarity search
- Saves index to `models/indexes/items.faiss`

### Step 4: Train Ranker

```bash
python scripts/train_ranker.py
```

**Duration:** ~10-15 minutes on CPU
**What it does:**
- Trains the DeepFM ranking model (5 epochs)
- Evaluates with AUC metric
- Saves checkpoint to `models/ranker/deepfm.pt`

**Expected output:**
```
Epoch 1/5
Train Loss: 0.6234 | Val Loss: 0.5932 | Val AUC: 0.7123
✓ Saved best model

Epoch 2/5
Train Loss: 0.5891 | Val Loss: 0.5743 | Val AUC: 0.7456
✓ Saved best model
...
```

### Step 5: Run End-to-End Demo

```bash
python scripts/demo_pipeline.py
```

**Duration:** <1 minute
**What it does:**
- Loads all trained models
- Generates recommendations for sample users
- Shows stage-by-stage candidate filtering
- Displays diversity and timing metrics

**Example output:**
```
User 42:
  Age: 35
  Location: 47
  Past purchases: 6

Pipeline Statistics:
  Pre-ranker: 1500 candidates (23.45 ms)
  Ranker: 150 candidates (48.23 ms)
  Re-ranker: 20 recommendations (8.12 ms)
  Total time: 79.80 ms

Recommendations:
 1. Item   3245 | Score: 0.8923 | Category: 12 | Price: $45.67
 2. Item   7891 | Score: 0.8712 | Category: 23 | Price: $32.99
 ...
```

## One-Command Setup (Alternative)

Run everything at once:

```bash
python scripts/run_all.py
```

This will execute all steps sequentially:
1. ~~Generate data~~ (already done)
2. Train pre-ranker
3. Build FAISS index
4. Train ranker
5. Run demo

**Total duration:** ~25-40 minutes on CPU

## Quick Test

Verify everything is working:

```bash
python scripts/quick_test.py
```

This runs a quick test suite to validate:
- Data loading
- Model instantiation
- Forward passes

## Usage Example

After training, use the pipeline in your code:

```python
from src.inference.pipeline import load_pipeline

# Load the complete pipeline
pipeline = load_pipeline(device='cpu')

# Get recommendations for a user
user_id = 42
recommendations, metadata = pipeline.recommend(
    user_id=user_id,
    n_final=20,        # Number of final recommendations
    prerank_k=1500,    # Candidates from pre-ranker
    rank_k=150         # Candidates from ranker
)

# Print results
for item_id, score in recommendations:
    item_details = pipeline.get_item_details(item_id)
    print(f"Item {item_id}: {score:.4f}")
    print(f"  Category: {item_details['category']}")
    print(f"  Price: ${item_details['price']:.2f}")
    print()

# Print timing
print(f"Total time: {metadata['total_time_ms']} ms")
```

## Customization

### Adjust Dataset Size

Edit `src/config/model_config.py`:

```python
DATA_CONFIG = {
    'num_users': 10000,      # Increase for larger dataset
    'num_items': 100000,     # More items = more realistic
    'num_interactions': 1000000,  # More interactions = better training
}
```

Then regenerate data:
```bash
python scripts/generate_data.py
```

### Tune Hyperparameters

Edit `src/config/model_config.py`:

```python
PRERANKER_CONFIG = {
    'embedding_dim': 256,    # Larger = more capacity
    'hidden_dims': [512, 256, 128],  # Deeper network
    'temperature': 0.05,     # Lower = sharper similarities
}

RANKER_CONFIG = {
    'embedding_dim': 32,     # Larger = more feature interaction
    'hidden_dims': [512, 256, 128, 64],  # Deeper network
}

RERANKER_CONFIG = {
    'epsilon': 0.15,         # More exploration
    'diversity_weight': 0.4, # Stronger diversity
    'freshness_weight': 0.3, # Stronger freshness bias
}
```

## Troubleshooting

### Out of Memory

If training fails with OOM:
1. Reduce batch size in `src/config/model_config.py`
2. Use smaller hidden dimensions
3. Train on GPU instead of CPU

### Slow Training

To speed up training:
1. Use GPU: `device='cuda'` (requires CUDA)
2. Reduce dataset size in config
3. Reduce number of epochs
4. Increase batch size (if memory allows)

### Import Errors

Make sure you're in the project root:
```bash
cd /Users/xianwu/SpyderProjects/meta
python scripts/train_preranker.py
```

## Performance Metrics

Expected metrics on the synthetic dataset:

| Metric | Expected Value |
|--------|---------------|
| Pre-ranker Recall@1500 | >0.95 |
| Ranker AUC | 0.70-0.80 |
| Inference time (per user) | 50-100ms |
| Category diversity (top 20) | 15-20 unique |
| Fresh items (<30 days) | 5-8 items |

## Next Steps

After completing the quick start:

1. **Experiment with features**: Add more user/item features
2. **Try different models**: Implement alternatives (NCF, LightGCN)
3. **Optimize inference**: Use ONNX, quantization, model distillation
4. **Add A/B testing**: Framework for experimentation
5. **Deploy**: Use FastAPI, Flask, or TorchServe
6. **Monitor**: Add logging, metrics, and performance tracking

## Resources

- `README.md` - Detailed documentation
- `IMPLEMENTATION_SUMMARY.md` - Technical overview
- `design.md` - Original design document
- Code comments - Throughout the codebase

## Getting Help

If you encounter issues:
1. Check `scripts/validate_setup.py` for missing components
2. Run `scripts/quick_test.py` to identify problems
3. Review error messages carefully
4. Check that all dependencies are installed

## Summary

✅ **Setup Complete**
- All code implemented (27 files)
- Data generated (1K users, 10K items)
- Tests passing

⏳ **Ready for Training**
1. Train pre-ranker (~15 min)
2. Build FAISS index (~1 min)
3. Train ranker (~12 min)
4. Run demo (<1 min)

🎯 **Total Time to Production**: ~30 minutes
