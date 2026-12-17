# Movie Recommendation System

A reproducible content-based movie recommender built with TF-IDF, cosine similarity, and Streamlit. The original Google Colab notebook is retained as a learning reference.

## Features
- Combines available metadata: genre, overview, keywords, cast, and director.
- Uses TF-IDF to represent movie descriptions and cosine similarity to rank candidates.
- Excludes the selected movie from its own recommendations.
- Handles missing optional metadata and unknown movie titles.
- Includes a lightweight Streamlit interface.

## Files
- app.py — Streamlit application and recommendation pipeline.
- movie recommendation.ipynb — original exploratory notebook.
- dataset.csv — not included; provide a dataset you are permitted to use.

## Dataset setup
Place dataset.csv in the repository root. It must contain a title column and at least one of genre, overview, keywords, cast, or director. The app detects which optional metadata columns are present. Respect the dataset's license; do not commit copyrighted data unless redistribution is allowed.

## Run locally
    python -m venv .venv
    # Windows: .venv\Scripts\activate
    # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

## How it works
1. Clean movie titles and combine available metadata.
2. Convert metadata into TF-IDF vectors.
3. Calculate cosine similarity.
4. Rank the most similar movies, excluding the selected title.

## Limitations and evaluation
This is a content-based recommender, not collaborative filtering. It does not learn from user ratings or viewing history. Similarity scores are not probabilities or quality ratings. Evaluate with a labelled relevance set and ranking metrics such as Precision@K, Recall@K, and NDCG@K before making quality claims.

The original notebook uses CountVectorizer and cosine similarity and expects dataset.csv in its working directory. The new app adds input validation, optional metadata handling, and an interactive interface.
