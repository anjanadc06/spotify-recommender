import streamlit as st
from songs import load_songs, search, recommend

st.set_page_config(page_title="Spotify Recommender", page_icon="🎵")
st.title("🎵 Spotify Song Recommender")


@st.cache_resource(show_spinner="Loading songs...")
def get_data():
    return load_songs()


df, X = get_data()
st.caption(f"{len(df):,} songs loaded")

query = st.text_input("Search for a song", placeholder="e.g. Believer")
if query.strip():
    matches = search(df, query)
    if matches.empty:
        st.error("No song found. Try another name.")
    else:
        idx = st.selectbox(
            "Pick the exact song", matches.index,
            format_func=lambda i: f"{df.at[i, 'track_name']} by {df.at[i, 'artists']}")
        n = st.slider("Number of recommendations", 3, 10, 5)
        same_genre = st.checkbox("Same genre only", value=True)
        st.write(f"Mood: **{df.at[idx, 'mood']}** | Genre: **{df.at[idx, 'track_genre']}**")
        st.subheader("Recommendations")
        table = recommend(df, X, idx, n, same_genre)
        st.dataframe(table[["track_name", "artists", "mood", "track_genre", "score"]],
                     hide_index=True)
