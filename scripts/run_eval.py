"""
Evaluate the HybridRecommender against the provided PopularityBaseline.
Run from the project root:
    python scripts/run_eval.py
"""
import sys
from pathlib import Path

# Allow imports from src/ and scripts/
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from scripts.evaluate import load_test_split, evaluate
from src.recommender import HybridRecommender
from src.data_loader import load_data


class PopularityBaseline:
    def __init__(self):
        self.top_apps: list[str] = []

    def fit(self, df: pd.DataFrame) -> None:
        self.top_apps = df["app_id"].value_counts().index.tolist()

    def recommend(self, user_id: str, n: int) -> list[str]:
        return self.top_apps[:n]


if __name__ == "__main__":
    print("Loading and splitting data/interactions.csv...")
    train_df, test_df = load_test_split("data/interactions.csv")
    print(f"  Train: {len(train_df):,} interactions")
    print(f"  Test:  {len(test_df):,} interactions")
    print(f"  Test users: {test_df['user_id'].nunique():,}")

    _, apps_df, users_df = load_data("data/")

    print("\n[Popularity Baseline]")
    baseline = PopularityBaseline()
    baseline.fit(train_df)
    baseline_results = evaluate(baseline, test_df, k=10)

    print("\n[HybridRecommender (ALS)]")
    model = HybridRecommender()
    model.fit(train_df, apps_df=apps_df, users_df=users_df)
    hybrid_results = evaluate(model, test_df, k=10)

    print("\n=== Improvement over Popularity Baseline ===")
    r_delta = hybrid_results["recall_at_k"] - baseline_results["recall_at_k"]
    n_delta = hybrid_results["ndcg_at_k"] - baseline_results["ndcg_at_k"]
    print(f"  Recall@10: {baseline_results['recall_at_k']:.4f} → {hybrid_results['recall_at_k']:.4f}  ({r_delta:+.4f})")
    print(f"  NDCG@10:   {baseline_results['ndcg_at_k']:.4f} → {hybrid_results['ndcg_at_k']:.4f}  ({n_delta:+.4f})")
