I want to create a product recommendation system. It contains the following modules: 
1. pre-ranker: narrow from **millions of items to ~1–2k candidates**
2. ranker: predict the LTR/conversion rate, go from 1-2k candidates to 1-2 hundreds of candidates
3. re-ranker: apply additional constrains and business rules; consider item/content diveristy and freshness; exploration vs exploitation

For pre-ranker module, i want to use two tower models: user tower and item tower.
For ranker: i want to use DeepFM
For re-ranker: just use simple multi-arm bandit - epsilon greedy algo

Help me implement those modules one-by-one using pytorch