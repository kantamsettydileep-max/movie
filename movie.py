import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("Movie Recommendation System")

# Load the dataset from the same folder as this app
movies = pd.read_csv(r"D:\movie_recomendation\movies_500.csv")

# Combine genres and descriptions for comparison
movies["features"] = (
    movies["genres"].fillna("") + " " +
    movies["description"].fillna("")
)

# Compare movies by their text
vectorizer = TfidfVectorizer(stop_words="english")
feature_matrix = vectorizer.fit_transform(movies["features"])
similarity = cosine_similarity(feature_matrix)

selected_movie = st.selectbox("Choose a movie", movies["title"])
number = st.slider("Number of recommendations", 1, 10, 5)

if st.button("Recommend"):
    movie_index = movies.index[
        movies["title"] == selected_movie
    ][0]

    scores = list(enumerate(similarity[movie_index]))
    scores.sort(key=lambda item: item[1], reverse=True)

    st.subheader("Recommended movies")
    shown = 0

    for index, score in scores:
        if index != movie_index:
            st.write(
                f"**{movies.iloc[index]['title']}** "
                f"({movies.iloc[index]['genres']})"
            )
            st.caption(f"Similarity: {score:.2f}")
            shown += 1

            if shown == number:
                break