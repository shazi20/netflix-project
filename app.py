import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    df = pd.read_csv("netflix_titles.csv")

    df['director'] = df['director'].fillna("Unknown")
    df['country'] = df['country'].fillna("Unknown")
    df['cast'] = df['cast'].fillna("Unknown")
    df['rating'] = df['rating'].fillna("Unknown")

    df['date_added'] = pd.to_datetime(df['date_added'], errors='coerce')
    df['year_added'] = df['date_added'].dt.year

    df['content'] = df['listed_in'] + " " + df['description']

    return df

df = load_data()

# =========================
# MODEL
# =========================
@st.cache_resource
def create_model(data):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(data['content'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim

cosine_sim = create_model(df)

# =========================
# RECOMMEND FUNCTION
# =========================
def recommend(title):
    try:
        index = df[df['title'] == title].index[0]
        scores = list(enumerate(cosine_sim[index]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        top_movies = scores[1:6]
        return [df.iloc[i[0]]['title'] for i in top_movies]
    except:
        return ["Error: Movie not found"]

# =========================
# UI TABS
# =========================
tab1, tab2 = st.tabs(["📊 Data Analysis", "🤖 Recommendation System"])

# =========================
# 📊 TAB 1: GRAPHS
# =========================
with tab1:
    st.title("📊 Netflix Data Analysis Dashboard")

    # Movies vs TV Shows
    type_counts = df['type'].value_counts()

    # Top countries
    countries = df['country'].str.split(", ").explode()
    top_countries = countries[countries != "Unknown"].value_counts().head(10)

    # Content over years
    content_year = df['year_added'].value_counts().sort_index()

    # Genres
    genres = df['listed_in'].str.split(", ").explode()
    top_genres = genres.value_counts().head(10)

    # Plot
    fig, ax = plt.subplots(2, 2, figsize=(14,10))

    # 1
    ax[0,0].bar(type_counts.index, type_counts.values)
    ax[0,0].set_title("Movies vs TV Shows")

    # 2
    ax[0,1].bar(top_countries.index, top_countries.values)
    ax[0,1].set_title("Top 10 Countries")
    ax[0,1].tick_params(axis='x', rotation=45)

    # 3
    ax[1,0].plot(content_year.index, content_year.values)
    ax[1,0].set_title("Content Added Over Years")

    # 4
    ax[1,1].bar(top_genres.index, top_genres.values)
    ax[1,1].set_title("Top Genres")
    ax[1,1].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    st.pyplot(fig)

# =========================
# 🤖 TAB 2: RECOMMENDATION
# =========================
with tab2:
    st.title("🎬 Netflix Recommendation System")

    movie = st.selectbox("Select a Movie", df['title'])

    if st.button("Recommend"):
        results = recommend(movie)
        st.write("### Recommended Movies:")
        for r in results:
            st.write("👉", r)