import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from songs import FEATURES, load_songs, search, recommend
import os
import warnings
warnings.filterwarnings("ignore")
os.makedirs("images", exist_ok=True)

# ════════════════════════════════════════════════════════
# STEP 1 — LOAD DATA
# ════════════════════════════════════════════════════════
print("📦 Loading dataset...")
df = pd.read_csv("dataset.csv")
print(f"Shape: {df.shape}")
print(df.head())

# ════════════════════════════════════════════════════════
# STEP 2 — CLEAN DATA
# ════════════════════════════════════════════════════════
print("\n🧹 Cleaning data...")
df.drop_duplicates(subset=["track_name", "artists"], inplace=True)
df.dropna(subset=["track_name", "artists", "energy", "danceability"], inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"Cleaned shape: {df.shape}")

# ════════════════════════════════════════════════════════
# STEP 3 — EDA VISUALIZATIONS
# ════════════════════════════════════════════════════════
print("\n🔍 Running EDA...")
sns.set_theme(style="whitegrid")

# Top 10 most popular artists
plt.figure(figsize=(12, 5))
top_artists = df.groupby("artists")["popularity"].mean().sort_values(ascending=False).head(10)
sns.barplot(x=top_artists.values, y=top_artists.index, palette="viridis")
plt.title("Top 10 Artists by Popularity")
plt.xlabel("Average Popularity")
plt.tight_layout()
plt.savefig("images/plot_01_top_artists.png", dpi=150)
plt.show()

# Energy vs Danceability
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df.sample(2000), x="energy", y="danceability",
                hue="valence", palette="RdYlGn", alpha=0.6)
plt.title("Energy vs Danceability (coloured by Mood/Valence)")
plt.tight_layout()
plt.savefig("images/plot_02_energy_vs_dance.png", dpi=150)
plt.show()

# Feature distributions
features = ["energy", "danceability", "valence", "acousticness", "tempo"]
fig, axes = plt.subplots(1, 5, figsize=(18, 4))
for i, feat in enumerate(features):
    axes[i].hist(df[feat], bins=40, color="steelblue", edgecolor="none", alpha=0.8)
    axes[i].set_title(feat)
plt.suptitle("Audio Feature Distributions")
plt.tight_layout()
plt.savefig("images/plot_03_feature_distributions.png", dpi=150)
plt.show()

# Popularity distribution
plt.figure(figsize=(8, 4))
sns.histplot(df["popularity"], bins=50, kde=True, color="coral")
plt.title("Song Popularity Distribution")
plt.tight_layout()
plt.savefig("images/plot_04_popularity.png", dpi=150)
plt.show()

# Elbow method and mood clusters
df, X = load_songs()
ks = range(2, 10)
inertias = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(X).inertia_ for k in ks]
plt.figure(figsize=(7, 4))
plt.plot(ks, inertias, "bo-")
plt.title("Elbow Method")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Inertia")
plt.tight_layout()
plt.savefig("images/plot_05_elbow.png", dpi=150)
plt.show()

print(df.groupby("mood")[FEATURES].mean().round(2).T.to_string())

plt.figure(figsize=(9, 5))
sns.scatterplot(data=df.sample(3000, random_state=42), x="energy", y="valence",
                hue="mood", palette="Set2", alpha=0.6)
plt.title("Song Mood Clusters")
plt.tight_layout()
plt.savefig("images/plot_06_mood_clusters.png", dpi=150)
plt.show()

# Quick test of the recommender
for title in ["Blinding Lights", "Shape of You", "Believer"]:
    idx = search(df, title).index[0]
    print(f"\n{df.at[idx, 'track_name']} by {df.at[idx, 'artists']} ({df.at[idx, 'mood']})")
    print(recommend(df, X, idx)[["track_name", "artists", "score"]].to_string(index=False))
