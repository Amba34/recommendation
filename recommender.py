# recommender.py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


class HybridRecommender:
    def __init__(self):
        self.movies = None

        # CF (SVD)
        self.svd = None
        self.user_factors = None       # shape: (n_users, k)
        self.item_factors = None       # shape: (n_items, k)
        self.user_map = None           # userId -> idx
        self.item_map = None           # movieId -> idx
        self.inv_item_map = None       # idx -> movieId
        self.global_mean = None
        self.item_mean = None          # movieId -> mean rating

        # Content (genres TF-IDF)
        self.tfidf = None
        self.tfidf_matrix = None       # shape: (n_movies, vocab)

    # ---------- utilities ----------

    def load_data(self):
        ratings = pd.read_csv("data/ratings.csv")
        self.movies = pd.read_csv("data/movies.csv")
        return ratings, self.movies

    def _build_rating_matrix(self, ratings):
        users = sorted(ratings["userId"].unique())
        items = sorted(ratings["movieId"].unique())

        self.user_map = {u: i for i, u in enumerate(users)}
        self.item_map = {m: j for j, m in enumerate(items)}
        self.inv_item_map = {j: m for m, j in self.item_map.items()}

        rows = ratings["userId"].map(self.user_map).values
        cols = ratings["movieId"].map(self.item_map).values
        data = ratings["rating"].astype(np.float32).values

        mat = sp.csr_matrix(
            (data, (rows, cols)),
            shape=(len(users), len(items))
        )
        return mat

    # ---------- training ----------

    def train_cf(self, ratings, n_components: int = 50):
        """Train collaborative filtering model using TruncatedSVD."""
        from sklearn.decomposition import TruncatedSVD

        self.global_mean = float(ratings["rating"].mean())
        self.item_mean = (
            ratings.groupby("movieId")["rating"]
            .mean()
            .to_dict()
        )

        R = self._build_rating_matrix(ratings)  # (n_users, n_items)
        n_users, n_items = R.shape

        # SVD components cannot exceed min(n_users, n_items) - 1
        max_components = max(1, min(n_users, n_items) - 1)
        if n_components > max_components:
            print(
                f"[WARN] Requested n_components={n_components} but "
                f"matrix supports at most {max_components}. "
                f"Using n_components={max_components} instead."
            )
            n_components = max_components

        self.svd = TruncatedSVD(
            n_components=n_components,
            random_state=42
        )
        self.user_factors = self.svd.fit_transform(R)      # (U, k)
        self.item_factors = self.svd.components_.T         # (I, k)

        # save CF artifacts
        import joblib
        joblib.dump(self.svd, "models/svd_model.pkl")
        joblib.dump(self.user_factors, "models/user_factors.pkl")
        joblib.dump(self.item_factors, "models/item_factors.pkl")
        joblib.dump(self.user_map, "models/user_map.pkl")
        joblib.dump(self.item_map, "models/item_map.pkl")
        joblib.dump(self.inv_item_map, "models/inv_item_map.pkl")
        joblib.dump(self.global_mean, "models/global_mean.pkl")
        joblib.dump(self.item_mean, "models/item_mean.pkl")


    def train_content(self):
        """Train TF-IDF model on movie genres."""
        movies = self.movies.copy()
        movies["genres"] = movies["genres"].replace(
            "(no genres listed)", "", regex=True
        )

        self.tfidf = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.tfidf.fit_transform(movies["genres"])

        joblib.dump(self.tfidf, "models/tfidf.pkl")
        joblib.dump(self.tfidf_matrix, "models/tfidf_matrix.pkl")

    # ---------- loading ----------

    def load_models(self):
        """Load all trained components from disk."""
        self.movies = pd.read_csv("data/movies.csv")

        self.svd = joblib.load("models/svd_model.pkl")
        self.user_factors = joblib.load("models/user_factors.pkl")
        self.item_factors = joblib.load("models/item_factors.pkl")
        self.user_map = joblib.load("models/user_map.pkl")
        self.item_map = joblib.load("models/item_map.pkl")
        self.inv_item_map = joblib.load("models/inv_item_map.pkl")
        self.global_mean = joblib.load("models/global_mean.pkl")
        self.item_mean = joblib.load("models/item_mean.pkl")

        self.tfidf = joblib.load("models/tfidf.pkl")
        self.tfidf_matrix = joblib.load("models/tfidf_matrix.pkl")

    # ---------- prediction helpers ----------

    def predict_cf(self, user_id: int, movie_id: int) -> float:
        """Predict rating using CF SVD. Fallback to means when needed."""
        # cold start cases
        if (self.user_map is None) or (self.item_map is None):
            return self.global_mean

        if user_id not in self.user_map and movie_id not in self.item_map:
            return self.global_mean

        if movie_id not in self.item_map:
            return self.global_mean

        if user_id not in self.user_map:
            return float(self.item_mean.get(movie_id, self.global_mean))

        u_idx = self.user_map[user_id]
        i_idx = self.item_map[movie_id]

        u_vec = self.user_factors[u_idx]
        i_vec = self.item_factors[i_idx]
        return float(np.dot(u_vec, i_vec))

    # ---------- hybrid recommendation ----------

    def hybrid_recommend(self, user_id: int, seed_title: str, top_n: int = 10):
        """
        Recommend movies for a given user, biased towards movies similar
        to `seed_title` in genre space + high CF score.
        """
        # locate seed movie index in movies dataframe
        matches = self.movies[self.movies["title"] == seed_title]
        if matches.empty:
            raise ValueError(f"Movie '{seed_title}' not found in dataset.")
        seed_idx = matches.index[0]

        # content similarity (cosine via dot product, since TF-IDF vectors are L2-normed)
        sim_vec = self.tfidf_matrix[seed_idx] @ self.tfidf_matrix.T
        sim_vec = sim_vec.toarray()[0]

        # candidate movies: ignore the seed itself
        candidate_indices = np.argsort(sim_vec)[::-1][1:300]

        scores = []
        for idx in candidate_indices:
            movie_id = int(self.movies.loc[idx, "movieId"])
            title = self.movies.loc[idx, "title"]
            sim_score = sim_vec[idx]

            cf_score = self.predict_cf(user_id, movie_id)

            # hybrid score: 60% CF, 40% content similarity
            final_score = 0.6 * cf_score + 0.4 * sim_score
            scores.append((title, final_score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_n]
