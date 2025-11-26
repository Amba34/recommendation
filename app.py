# app.py
import streamlit as st
from recommender import HybridRecommender

st.set_page_config(page_title="Hybrid Movie Recommender", layout="wide")
st.title("🎬 Hybrid Recommendation System (SVD + Metadata)")

st.markdown(
    """
This app uses a **hybrid recommender**:

- **SVD-based collaborative filtering** on user–item ratings  
- **Content-based filtering** on movie genres (TF-IDF)  
- Combined into a single hybrid score to suggest movies.
"""
)

@st.cache_resource
def load_rec():
    rec = HybridRecommender()
    rec.load_models()
    return rec

rec = load_rec()

all_users = list(rec.user_map.keys())
all_users.sort()
all_titles = rec.movies["title"].tolist()

col1, col2 = st.columns(2)

with col1:
    user_id = st.selectbox("Select a user ID from the dataset:", all_users, index=0)

with col2:
    seed_title = st.selectbox("Select a movie you like (seed):", all_titles, index=0)

top_n = st.slider("Number of recommendations", 5, 20, 10)

if st.button("Recommend"):
    try:
        results = rec.hybrid_recommend(user_id=user_id, seed_title=seed_title, top_n=top_n)
        st.subheader("Recommended Movies")
        for rank, (title, score) in enumerate(results, start=1):
            st.write(f"{rank}. **{title}**  — score: `{score:.3f}`")
    except ValueError as e:
        st.error(str(e))
