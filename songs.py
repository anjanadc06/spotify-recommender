"""Shared data loading, mood clustering and recommendation logic."""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

FEATURES = ["energy", "danceability", "valence", "acousticness",
            "instrumentalness", "tempo", "loudness", "speechiness"]


def name_clusters(centers):
    """Name each cluster from its average features (cluster numbers are arbitrary)."""
    left = centers.copy()
    names = {}
    for mood, feature in [("Speech Heavy", "speechiness"),
                          ("Calm & Instrumental", "instrumentalness"),
                          ("Happy & Danceable", "valence"),
                          ("High Energy", "energy")]:
        cluster = left[feature].idxmax()
        names[cluster] = mood
        left = left.drop(cluster)
    names[left.index[0]] = "Chill & Acoustic"
    return names


def load_songs(path="dataset.csv"):
    df = pd.read_csv(path)
    df = df.dropna(subset=FEATURES + ["track_name", "artists"])
    df = df.drop_duplicates(subset=["track_name", "artists"]).reset_index(drop=True)
    X = StandardScaler().fit_transform(df[FEATURES])
    df["cluster"] = KMeans(n_clusters=5, random_state=42, n_init=10).fit_predict(X)
    df["mood"] = df["cluster"].map(name_clusters(df.groupby("cluster")[FEATURES].mean()))
    return df, X


def search(df, query, limit=20):
    """Songs whose title contains the query: exact titles first, then by popularity."""
    query = query.strip().lower()
    titles = df["track_name"].str.lower()
    matches = df[titles.str.contains(query, regex=False)]
    exact = titles[matches.index] == query
    return (matches.assign(exact=exact)
            .sort_values(["exact", "popularity"], ascending=False)
            .head(limit))


def recommend(df, X, idx, n=5, same_genre=True):
    """Most similar songs to row idx, computing only that one row of similarities."""
    scores = pd.Series(cosine_similarity(X[[idx]], X)[0], index=df.index).drop(idx)
    if same_genre:
        scores = scores[df.loc[scores.index, "track_genre"] == df.at[idx, "track_genre"]]
    top = scores.nlargest(n)
    return df.loc[top.index].assign(score=top.values)
