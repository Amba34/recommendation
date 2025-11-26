# train.py
from pathlib import Path
import numpy as np
import pandas as pd

from recommender import HybridRecommender

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

def precision_at_k(model: HybridRecommender, ratings: pd.DataFrame, k: int = 10, n_users_eval: int = 300) -> float:
    """
    Simple Precision@k evaluation for CF model only.
    Uses existing users; relevant items = rating >= 4.0
    """
    users = ratings["userId"].unique()[:n_users_eval]
    precisions = []

    for u in users:
        user_rows = ratings[ratings["userId"] == u]
        relevant_items = user_rows[user_rows["rating"] >= 4.0]["movieId"].tolist()
        if len(relevant_items) == 0:
            continue

        # score all movies for this user
        all_movie_ids = ratings["movieId"].unique()
        scores = []
        for m in all_movie_ids:
            s = model.predict_cf(u, m)
            scores.append((m, s))

        topk = sorted(scores, key=lambda x: x[1], reverse=True)[:k]
        topk_ids = [m for m, _ in topk]

        hits = len(set(topk_ids) & set(relevant_items))
        precisions.append(hits / k)

    return float(np.mean(precisions)) if precisions else 0.0


def main():
    rec = HybridRecommender()
    ratings, movies = rec.load_data()

    print(f"Total interactions: {len(ratings)}")  # > 100,000 for MovieLens small

    # 1) Train CF (SVD)
    print("Training collaborative filtering (TruncatedSVD)...")
    rec.train_cf(ratings, n_components=50)

    # 2) Train content (TF-IDF) on genres
    print("Training content-based TF-IDF on genres...")
    rec.train_content()

    # 3) Quick metric: Precision@10 for CF model
    print("Evaluating CF model (Precision@10)...")
    p_at_10 = precision_at_k(rec, ratings, k=10, n_users_eval=300)
    print(f"Precision@10 (CF SVD): {p_at_10:.4f}")

    print("✅ Training complete. Models saved in 'models/'.")


if __name__ == "__main__":
    main()
