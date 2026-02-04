# Reranker Explanation

## Overview

The reranker is the **final stage** in the three-stage recommendation pipeline. It takes 150 candidates from the ranker and produces the top N recommendations with diversity and freshness considerations.

## Reranker Architecture: Epsilon-Greedy Multi-Armed Bandit

Located in `src/models/reranker/multi_armed_bandit.py`, the reranker uses an **epsilon-greedy strategy** that balances:
- **Exploitation** (90%): Select items with best scores, adjusted for diversity/freshness
- **Exploration** (10%): Select diverse/fresh items to discover new preferences

### Key Components

1. **Epsilon-Greedy Strategy** (`multi_armed_bandit.py`)
2. **Diversity Scorer** (`diversity.py`)
3. **Freshness Scorer** (`freshness.py`)

---

## How It Works: Step-by-Step

### Input (from Ranker stage)
```python
candidates = [
    (item_123, 0.92),  # 150 items with scores
    (item_456, 0.89),
    (item_789, 0.85),
    ...
]
```

### Main Algorithm

The `rerank()` method in `multi_armed_bandit.py:91-137`:

```python
def rerank(self, candidates, items_df, n_final=20):
    # Initialize
    candidates_df = items_df.loc[item_ids].copy()
    candidates_df['score'] = scores
    selected_items = pd.DataFrame()  # Track selected items

    # Select items one by one
    for position in range(n_final):
        # Step 1: Decide explore vs exploit
        if random.random() < self.epsilon:  # 10% chance
            selected_idx = self._explore(...)
        else:  # 90% chance
            selected_idx = self._exploit(...)

        # Step 2: Add to results
        selected_items.append(selected_idx)

        # Step 3: Remove from candidates
        candidates_df.drop(selected_idx)
```

**Key insight**: Items are selected **sequentially**, not all at once. Each selection considers what was already selected.

---

## Strategy 1: Exploit (90% of selections)

Located in `_exploit()` at `multi_armed_bandit.py:60-89`:

```python
def _exploit(self, candidates, selected_items):
    adjusted_scores = []

    for item in candidates:
        # Start with ranker score
        base_score = item['score']  # e.g., 0.92

        # Adjust for diversity
        diversity_adjusted = self.diversity_scorer.adjust_score_for_diversity(
            item, selected_items, base_score
        )

        # Adjust for freshness
        final_score = self.freshness_scorer.adjust_score_for_freshness(
            item, diversity_adjusted
        )

        adjusted_scores.append(final_score)

    # Pick highest adjusted score
    return argmax(adjusted_scores)
```

### Example Calculation:

```python
# Item 1: Electronics laptop
base_score = 0.92
diversity_score = 0.8  # 80% different from selected categories
diversity_adjusted = 0.7 * 0.92 + 0.3 * 0.8 = 0.884

freshness_score = exp(-10 / 30) = 0.717  # 10 days old
final_score = 0.8 * 0.884 + 0.2 * 0.717 = 0.851
```

---

## Strategy 2: Explore (10% of selections)

Located in `_explore()` at `multi_armed_bandit.py:30-58`:

```python
def _explore(self, candidates, selected_items):
    exploration_scores = []

    for item in candidates:
        # Ignore ranker score, focus on diversity + freshness
        diversity_score = self.diversity_scorer.compute_category_diversity(
            item, selected_items
        )

        freshness_score = self.freshness_scorer.compute_freshness_score(
            item['days_since_launch']
        )

        # Equal weight to diversity and freshness
        exploration_score = 0.5 * diversity_score + 0.5 * freshness_score
        exploration_scores.append(exploration_score)

    # Pick highest exploration score
    return argmax(exploration_scores)
```

**Purpose**: Discover potentially good items that ranker scored low but are diverse/fresh.

---

## Diversity Scoring

Located in `src/models/reranker/diversity.py`

### Simple Category Diversity

From `diversity.py:14-35`:

```python
def compute_category_diversity(self, candidate, selected_items):
    if len(selected_items) == 0:
        return 1.0  # First item is always diverse

    candidate_category = candidate['category']  # e.g., "Electronics"
    selected_categories = selected_items['category'].values
    # e.g., ["Books", "Books", "Clothing"]

    # Count how many are different
    is_different = (selected_categories != candidate_category)
    # [True, True, True] = all different

    diversity_score = is_different.mean()
    # 3/3 = 1.0 (highly diverse!)

    return diversity_score
```

### MMR (Maximal Marginal Relevance) - Advanced

From `diversity.py:37-81`, the system also supports MMR which considers:
- **Category similarity**: Same category?
- **Brand similarity**: Same brand?
- **Price similarity**: Similar price?

```python
MMR = λ * Relevance - (1-λ) * max(Similarity)
```

**Example**:
- Candidate: Electronics laptop, $1000, brand "Apple"
- Already selected: Electronics phone, $800, brand "Samsung"

```python
category_sim = 1.0  # Same category (Electronics)
brand_sim = 0.0     # Different brand
price_sim = 0.8     # Similar price

similarity = 0.5 * 1.0 + 0.3 * 0.0 + 0.2 * 0.8 = 0.66
mmr_score = 0.5 * 0.92 - 0.5 * 0.66 = 0.13  # Penalized for similarity!
```

---

## Freshness Scoring

Located in `src/models/reranker/freshness.py`

### Exponential Decay

From `freshness.py:19-32`:

```python
def compute_freshness_score(self, days_since_launch):
    # Score decays exponentially
    freshness_score = exp(-days_since_launch / decay_days)
    return freshness_score
```

**Examples**:
- Item launched **today** (0 days): `exp(0) = 1.0` (max freshness!)
- Item launched **30 days ago**: `exp(-1) = 0.37` (37% freshness)
- Item launched **90 days ago**: `exp(-3) = 0.05` (5% freshness)

### Freshness Adjustment

From `freshness.py:34-52`:

```python
adjusted_score = 0.8 * base_score + 0.2 * freshness_score
```

**Example**:
- Base score: 0.90
- Freshness score: 1.0 (new item)
- Adjusted: `0.8 * 0.90 + 0.2 * 1.0 = 0.92` ↑ (boosted!)

- Base score: 0.90
- Freshness score: 0.1 (old item)
- Adjusted: `0.8 * 0.90 + 0.2 * 0.1 = 0.74` ↓ (penalized!)

---

## Complete Example: Selecting Top 3 Items

### Initial State
```
Candidates (from ranker):
1. Laptop (Electronics) - score: 0.92, days: 10
2. Book (Books) - score: 0.89, days: 60
3. Phone (Electronics) - score: 0.85, days: 2
4. Shoes (Clothing) - score: 0.82, days: 100

Selected: []
```

### Position 1: First selection (90% → Exploit)
```python
Item 1: 0.7*0.92 + 0.3*1.0 = 0.944  # High score, diverse (first item)
Item 2: 0.7*0.89 + 0.3*1.0 = 0.923
Item 3: 0.7*0.85 + 0.3*1.0 = 0.895
Item 4: 0.7*0.82 + 0.3*1.0 = 0.874

✅ Selected: Laptop (item 1)
```

### Position 2: Second selection (10% → Explore)
```python
# Ignore ranker scores, focus on diversity + freshness

Item 2 (Books):
  diversity = 1.0 (different from Laptop)
  freshness = exp(-60/30) = 0.135
  exploration_score = 0.5*1.0 + 0.5*0.135 = 0.568

Item 3 (Phone):
  diversity = 0.0 (same category as Laptop!)
  freshness = exp(-2/30) = 0.935
  exploration_score = 0.5*0.0 + 0.5*0.935 = 0.468

Item 4 (Shoes):
  diversity = 1.0 (different from Laptop)
  freshness = exp(-100/30) = 0.035
  exploration_score = 0.5*1.0 + 0.5*0.035 = 0.518

✅ Selected: Book (item 2) - most diverse + reasonably fresh
```

### Position 3: Third selection (90% → Exploit)
```python
Item 3 (Phone):
  base = 0.85
  diversity = 0.5 (50% different from [Laptop, Book])
  div_adjusted = 0.7*0.85 + 0.3*0.5 = 0.745
  freshness = 0.935
  final = 0.8*0.745 + 0.2*0.935 = 0.783

Item 4 (Shoes):
  base = 0.82
  diversity = 1.0 (100% different from [Laptop, Book])
  div_adjusted = 0.7*0.82 + 0.3*1.0 = 0.874
  freshness = 0.035
  final = 0.8*0.874 + 0.2*0.035 = 0.706

✅ Selected: Phone (item 3) - balanced score
```

**Final top 3**: Laptop, Book, Phone

---

## How It Fits in the Pipeline

From `src/inference/pipeline.py:103-107`:

```python
# Stage 1: Pre-ranker
candidates_prerank = preranker.retrieve(user, top_k=1500)  # ~20ms

# Stage 2: Ranker
candidates_rank = ranker.rank(user, candidates_prerank, top_k=150)  # ~50ms

# Stage 3: Re-ranker
final = reranker.rerank(candidates_rank, items_df, n_final=20)  # ~10ms
```

---

## Key Design Decisions

1. **No Training Required**: Rule-based algorithm (unlike pre-ranker/ranker)
2. **Sequential Selection**: Each pick considers previous picks (greedy)
3. **Epsilon-Greedy**: Balance between quality (exploit) and discovery (explore)
4. **Online Learning Ready**: Has `update_stats()` method (`multi_armed_bandit.py:139-158`) for collecting feedback
5. **Fast**: Simple scoring functions, no neural networks (~10ms)

---

## Configuration

Default parameters in `src/config/model_config.py`:

```python
RERANKER_CONFIG = {
    'epsilon': 0.1,              # 10% exploration
    'diversity_weight': 0.3,     # 30% weight for diversity
    'freshness_weight': 0.2,     # 20% weight for freshness
    'freshness_decay_days': 30   # 30-day half-life
}
```

---

## Key Files

- `src/models/reranker/multi_armed_bandit.py`: Main epsilon-greedy logic
- `src/models/reranker/diversity.py`: Diversity scoring (category, MMR)
- `src/models/reranker/freshness.py`: Freshness scoring (exponential decay)
- `src/inference/pipeline.py`: Integration with full pipeline

---

## Summary

The reranker ensures your final recommendations are:
- ✅ **Accurate**: Based on ranker scores (exploitation)
- ✅ **Diverse**: Not all from the same category
- ✅ **Fresh**: New items get visibility
- ✅ **Exploratory**: 10% chance to discover hidden gems

The result is a balanced, engaging recommendation experience for users! 🎯
