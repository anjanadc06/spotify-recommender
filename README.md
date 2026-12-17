# 🎵 Spotify Song Recommender

Analyzes 80k+ unique Spotify songs and recommends similar tracks based on audio features like energy, danceability, valence, and tempo. Songs are clustered into 5 mood groups (named from each cluster's average features) using KMeans, and recommendations are made using cosine similarity.

**Live demo:** https://spotify-recommender-b8j6qwtqcsrpgnk3taeyvg.streamlit.app/

## Tech Stack
Python, Pandas, Scikit-learn, Matplotlib, Streamlit

## Setup
```bash
git clone https://github.com/anjanadc06/spotify-recommender.git
cd spotify-recommender
pip install -r requirements.txt
python recommender.py    # run analysis + build recommender
streamlit run app.py     # launch web app
```

## Mood Clusters
Chill & Acoustic, High Energy, Happy & Danceable, Calm & Instrumental, Speech Heavy

![Mood clusters](images/plot_06_mood_clusters.png)

## Dataset
[Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) by maharshipandya
