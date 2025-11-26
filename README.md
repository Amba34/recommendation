# Movie Recommendation System

A machine learning-based movie recommendation system that uses **Collaborative Filtering**, **Content-Based Filtering**, and a **Hybrid approach** to suggest movies based on user preferences.

## Features

- **Three Recommendation Algorithms**:
  - Collaborative Filtering: Recommends based on similar users' preferences
  - Content-Based Filtering: Recommends based on movie genres and attributes
  - Hybrid Model: Combines both approaches (70% CF + 30% CB)
  
- **Interactive Web Dashboard**: Streamlit-based UI for real-time recommendations
- **Evaluation Metrics**: RMSE and MAE to measure model performance
- **MovieLens-style Dataset**: Sample ratings and movie metadata

## Project Structure

```
recommendation-system/
│
├── data/
│   ├── ratings.csv         # User ratings dataset
│   └── movies.csv          # Movie metadata (titles, genres)
├── models/                 # Trained models (auto-generated)
│   ├── cf_model.pkl
│   ├── cb_model.pkl
│   ├── hybrid_model.pkl
│   └── movies_data.csv
├── train.py                # Training script
├── recommender.py          # Recommendation algorithms
├── app.py                  # Streamlit dashboard
├── requirements.txt        # Python dependencies
├── .gitignore
└── README.md
```

## Installation

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd recommendation-system
```

2. **Create virtual environment** (recommended)
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

## Usage

### Train the Models

```bash
python train.py
```

This will:
- Load ratings and movie data from `data/` directory
- Split data into train/test sets (80/20)
- Train three models: Collaborative Filtering, Content-Based, and Hybrid
- Evaluate models using RMSE and MAE metrics
- Save trained models to `models/` directory

**Expected Output:**
```
Loading data...
Dataset: 120 ratings, 11 movies, 10 users
Train: 96, Test: 24

Training Collaborative Filtering Model...
Collaborative Filtering - RMSE: X.XXXX, MAE: X.XXXX

Training Content-Based Model...
Content-Based - RMSE: X.XXXX, MAE: X.XXXX

Training Hybrid Model...
Hybrid Model - RMSE: X.XXXX, MAE: X.XXXX

Training complete! Models saved to models/ directory.
```

### Run the Dashboard

```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501` to:
- Select a user ID
- Choose recommendation algorithm (Hybrid, Collaborative, or Content-Based)
- Get personalized movie recommendations
- View predicted ratings and movie details
- Browse the complete movie database

## Dataset

### ratings.csv
- **120 ratings** from 10 users on 11 movies
- Columns: `userId`, `movieId`, `rating`, `timestamp`
- Ratings range from 1.0 to 5.0

### movies.csv
- **11 classic movies** with metadata
- Columns: `movieId`, `title`, `genres`
- Movies include: Toy Story, Star Wars, Forrest Gump, Jurassic Park, etc.

## Algorithms

### 1. Collaborative Filtering
- **Method**: User-based collaborative filtering
- **Similarity**: Cosine similarity on user-item matrix
- **Approach**: "Users who liked what you liked also enjoyed these movies"
- **Pros**: Discovers new genres based on community behavior
- **Cons**: Cold start problem for new users

### 2. Content-Based Filtering
- **Method**: Item similarity based on genres
- **Features**: TF-IDF vectorization of movie genres
- **Similarity**: Cosine similarity between movies
- **Approach**: "Here are movies similar to ones you've rated highly"
- **Pros**: Works for new users with limited ratings
- **Cons**: Limited diversity, stuck in genre bubble

### 3. Hybrid Model
- **Method**: Weighted combination of CF and CB
- **Weights**: 70% Collaborative + 30% Content-Based
- **Approach**: Best of both worlds
- **Pros**: Balanced recommendations, better accuracy
- **Cons**: Requires both models to be trained

## Evaluation Metrics

- **RMSE (Root Mean Squared Error)**: Measures prediction accuracy
- **MAE (Mean Absolute Error)**: Average prediction error

Lower values indicate better performance.

## Customization

### Add More Data
Expand `data/ratings.csv` with more user ratings:
```csv
userId,movieId,rating,timestamp
11,1,4.5,1234567890
```

Add movies to `data/movies.csv`:
```csv
movieId,title,genres
999,New Movie (2025),Action|Adventure
```

### Adjust Hybrid Weights
In `train.py`, modify the hybrid model weights:
```python
hybrid_model = HybridRecommender(cf_weight=0.7, cb_weight=0.3)
```

### Change Number of Recommendations
In the dashboard, use the slider or modify default in `app.py`:
```python
n_recommendations = st.slider("Number of Recommendations", 5, 20, 10)
```

## Requirements

- Python 3.7+
- pandas
- numpy
- scikit-learn
- streamlit
- joblib
- scipy

## Future Enhancements

- [ ] Deep learning models (Neural Collaborative Filtering)
- [ ] Matrix factorization (SVD, NMF)
- [ ] Real-time rating updates
- [ ] User authentication
- [ ] Movie poster images
- [ ] Rating prediction API
- [ ] A/B testing different algorithms

## Contributing

Contributions are welcome! Feel free to:
- Add more sophisticated algorithms
- Improve the UI/UX
- Add more evaluation metrics
- Expand the dataset
- Fix bugs or optimize code

## License

MIT License

## Author

Created as a demonstration project for movie recommendation systems using machine learning.

## Acknowledgments

- Dataset inspired by MovieLens
- Built with Streamlit for rapid prototyping
- Uses scikit-learn for ML algorithms
