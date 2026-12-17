from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path("dataset.csv")

@st.cache_data
def load_movies(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "title" not in df.columns:
        raise ValueError("Dataset must contain a title column.")
    fields = [c for c in ("genre", "overview", "keywords", "cast", "director") if c in df.columns]
    if not fields:
        raise ValueError("Add at least one metadata column: genre, overview, keywords, cast, director.")
    df = df.dropna(subset=["title"]).copy()
    df["title"] = df["title"].astype(str).str.strip()
    df = df[df["title"] != ""].drop_duplicates(subset=["title"]).reset_index(drop=True)
    df["features"] = df[fields].fillna("").astype(str).agg(" ".join, axis=1)
    return df

@st.cache_resource
def build_similarity(features: tuple[str, ...]):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=30000)
    matrix = vectorizer.fit_transform(features)
    return cosine_similarity(matrix)

def recommend(title: str, movies: pd.DataFrame, similarity, limit: int = 5) -> pd.DataFrame:
    matches = movies.index[movies["title"].str.casefold() == title.casefold()].tolist()
    if not matches:
        raise ValueError(f"'{title}' was not found. Choose a title from the available list.")
    selected = matches[0]
    ranked = sorted(enumerate(similarity[selected]), key=lambda x: x[1], reverse=True)
    ranked = [(idx, score) for idx, score in ranked if idx != selected][:limit]
    result = movies.iloc[[idx for idx, _ in ranked]].copy()
    result["similarity"] = [score for _, score in ranked]
    return result

st.set_page_config(page_title="MovieMatch", page_icon="🎬", layout="wide")
st.title("🎬 MovieMatch")
st.caption("Content-based recommendations using TF-IDF and cosine similarity.")
if not DATA_PATH.exists():
    st.error("Dataset not found. Put a CSV named dataset.csv in the project root.")
    st.info("Required column: title. Add at least one of genre, overview, keywords, cast, director.")
    st.stop()
try:
    movies = load_movies(str(DATA_PATH))
    similarity = build_similarity(tuple(movies["features"].tolist()))
except Exception as exc:
    st.error(f"Could not prepare the recommender: {exc}")
    st.stop()
st.success(f"Loaded {len(movies):,} unique movies.")
selected = st.selectbox("Choose a movie", movies["title"].tolist())
count = st.slider("Recommendations", 3, 10, 5)
if st.button("Find similar movies", type="primary"):
    try:
        results = recommend(selected, movies, similarity, count)
        st.subheader(f"Because you selected: {selected}")
        for _, movie in results.iterrows():
            with st.container(border=True):
                st.markdown(f"**{movie['title']}**")
                if "genre" in movie and pd.notna(movie["genre"]):
                    st.caption(str(movie["genre"]))
                if "overview" in movie and pd.notna(movie["overview"]):
                    st.write(str(movie["overview"]))
                st.progress(float(max(0, min(1, movie["similarity"]))))
                st.caption(f"Metadata similarity: {movie['similarity']:.1%} (not a user rating)")
    except ValueError as exc:
        st.warning(str(exc))
