import glob
import os
import shutil
import subprocess
import uuid
from typing import List, Optional

import numpy as np
import pandas as pd
import requests
import yt_dlp
from bs4 import BeautifulSoup
from fastapi import Body, FastAPI, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langdetect import detect_langs
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from app.emotion_utils import combine_predictions
from app.predict_audio import predict_audio_emotion
from app.predict_lyrics import predict_lyrics_emotion

TMP_DIR = "tmp_audio"
os.makedirs(TMP_DIR, exist_ok=True)

app = FastAPI()
PRED_CACHE = {}

# ✅ CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TrackIn(BaseModel):
    title: str
    artist: str

class TrackOut(TrackIn):
    is_english: bool
    reason: Optional[str] = None

LANG_CACHE = {}  # (title::artist) -> bool

# === Load Data ===
df_movies = pd.read_csv("movie_emotion_with_sbert_new.csv")
df_movies.drop_duplicates(subset="title", inplace=True)
emotion_cols = ["happy", "sad", "angry", "relaxed"]


df_movies["synopsis_embedding"] = df_movies["synopsis_embedding"].apply(
    lambda x: np.fromstring(x.strip("[]"), sep=" ")
)
movie_emotion_vectors = df_movies[emotion_cols].values
movie_synopsis_vectors = np.vstack(df_movies["synopsis_embedding"].values)

# === Load SBERT model ===
sbert_model = SentenceTransformer("all-MiniLM-L6-v2")

def is_english_text(text: str, min_prob: float = 0.80) -> bool:
    try:
        langs = detect_langs(text)
        # langs is like [en:0.99, es:0.01]
        for lp in langs:
            if lp.lang == "en" and lp.prob >= min_prob:
                return True
    except Exception:
        pass
    return False

# === Recommendation Logic ===
def recommend_movies(user_emotion_vec, user_lyrics_vec, top_n=5, alpha=0.4, beta=0.3):
    # semantic similarity (lyrics-to-synopsis)
    context_sim = cosine_similarity([user_lyrics_vec], movie_synopsis_vectors).flatten()
    emotion_sim = cosine_similarity([user_emotion_vec], movie_emotion_vectors).flatten()

    final_scores = alpha * emotion_sim + (1 - alpha) * context_sim

    top_indices = final_scores.argsort()[::-1][:top_n]
    recs = df_movies.iloc[top_indices][["title", "poster_url", *emotion_cols]].copy()
    recs["semantic_score"] = context_sim[top_indices]
    recs["emotion_score"] = emotion_sim[top_indices]
    recs["final_score"] = final_scores[top_indices]
    return recs.to_dict(orient="records")

# === Genius Lyrics Scraper ===
GENIUS_API_TOKEN = "ADD API TOKEN"

def get_lyrics_from_genius(track_title, artist_name):
    query = f"{track_title} {artist_name}"
    print("🔍 Searching Genius for lyrics:", query)

    res = requests.get(
        f"https://api.genius.com/search?q={query}",
        headers={"Authorization": f"Bearer {GENIUS_API_TOKEN}"}
    )
    json_res = res.json()
    hits = json_res["response"]["hits"]
    if not hits:
        print("❌ No Genius hits found.")
        return ""

    url = hits[0]["result"]["url"]
    print("📝 Genius URL:", url)

    page = requests.get(url)
    html = BeautifulSoup(page.text, "html.parser")
    containers = html.find_all("div", {"data-lyrics-container": "true"})
    lyrics = "\n".join([div.get_text(separator="\n") for div in containers]).strip()
    if not lyrics:
        print("❌ No lyrics extracted from page.")
    return lyrics

# === YouTube Downloader ===
def download_audio_youtube(query: str, base_name: str) -> str:
    """
    Downloads the first YouTube search result's audio and converts to MP3.
    Returns the absolute path to the audio file.
    """
    outtmpl = os.path.join(TMP_DIR, f"{base_name}.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": True,
        "ignoreerrors": True,
        "retries": 3,
        # Helps with YouTube SABR streaming issue:
        "extractor_args": {"youtube": {"player_client": ["android"]}},
        # Convert to mp3 so downstream code always knows the extension
        "postprocessors": [
            {"key": "FFmpegExtractAudio", "preferredcodec": "mp3", "preferredquality": "192"}
        ],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"ytsearch1:{query}", download=True)
        if not info:
            raise RuntimeError("yt-dlp returned no info")
        # Search results return a playlist-like dict
        if "entries" in info and info["entries"]:
            info = info["entries"][0]
        if not info:
            raise RuntimeError("No entries from YouTube search")

    # After postprocessing, file should be .mp3. Verify and fallback to any ext if needed.
    mp3_path = os.path.join(TMP_DIR, f"{base_name}.mp3")
    if os.path.exists(mp3_path):
        return mp3_path

    # Fallback: pick whatever file yt-dlp created
    matches = glob.glob(os.path.join(TMP_DIR, f"{base_name}.*"))
    if matches:
        return matches[0]

    raise FileNotFoundError(f"Audio file was not created for query: {query}")

# === Main Endpoint ===
@app.post("/predict")
async def predict_emotion(track_title: str = Form(...), artist_name: str = Form(...)):
    audio_path = None
    try:
        print("🎵 Track:", track_title, "| 🎤 Artist:", artist_name)

        query = f"{track_title} {artist_name}"
        lyrics = get_lyrics_from_genius(track_title, artist_name)
        if not lyrics:
            return JSONResponse(status_code=400, content={"error": "Lyrics not found"})

        file_id = str(uuid.uuid4())
        audio_path = download_audio_youtube(query, f"temp_{file_id}")

        print("📊 Analyzing audio...")
        audio_pred = predict_audio_emotion(audio_path)
        print("📊 Analyzing lyrics...")
        lyrics_pred = predict_lyrics_emotion(lyrics)

        combined = combine_predictions(audio_pred, lyrics_pred)
        print("✅ Combined emotion vector:", combined)

        recommendations = recommend_movies(list(combined.values()), lyrics)

        return JSONResponse(content={
            "audio": audio_pred,
            "lyrics": lyrics_pred,
            "ensemble": combined,
            "recommendations": recommendations
        })

    except Exception as e:
        print("❌ Exception during /predict:", str(e))
        return JSONResponse(status_code=500, content={"error": str(e)})

    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)

@app.post("/predict_batch")
async def predict_emotion_batch(request: Request):
    form = await request.form()

    try:
        # ----- inputs -----
        track_count = int(form.get("track_count", 0))
        selected_titles_raw = form.get("selected_titles", "") or ""
        selected_titles = [t.strip() for t in selected_titles_raw.split(",") if t.strip()]

        
        alpha = 0.9  

        if track_count <= 0:
            return JSONResponse(status_code=400, content={"error": "track_count must be > 0"})

        # ----- accumulators -----
        total_emotion_vec = np.zeros(len(emotion_cols), dtype=float)
        collected_lyrics: List[str] = []
        num_valid_tracks = 0

        # ----- process each track; failures are skipped -----
        for i in range(track_count):
            title = form.get(f"track_title_{i}")
            artist = form.get(f"artist_name_{i}")
            if not title or not artist:
                print(f"[warn] Missing title/artist for index {i}, skipping")
                continue

            try:
                # 1) lyrics
                lyrics = get_lyrics_from_genius(title, artist)
                if not lyrics:
                    print(f"[warn] No lyrics for {title} - {artist}, skipping")
                    continue

                # 1a) language filter (skip non-English)
                if not is_english_text(lyrics, min_prob=0.80):
                    print(f"[warn] Non-English lyrics for {title} - {artist}, skipping")
                    continue

                # 2) audio dl + analysis
                file_id = str(uuid.uuid4())
                audio_path = None
                try:
                    audio_path = download_audio_youtube(f"{title} {artist}", f"temp_{file_id}")
                    audio_pred = predict_audio_emotion(audio_path)  # expects a filepath
                finally:
                    # cleanup even if predict_audio_emotion fails
                    if audio_path and os.path.exists(audio_path):
                        try:
                            os.remove(audio_path)
                        except Exception as rm_err:
                            print(f"[warn] Could not remove {audio_path}: {rm_err}")

                # 3) lyrics analysis
                lyrics_pred = predict_lyrics_emotion(lyrics)

                # 4) combine and accumulate
                combined = combine_predictions(audio_pred, lyrics_pred)  # dict of emotion -> float
                total_emotion_vec += np.array(list(combined.values()), dtype=float)
                collected_lyrics.append(lyrics)
                num_valid_tracks += 1

            except Exception as track_err:
                print(f"[warn] Skipping '{title} - {artist}' due to error: {track_err}")
                continue

        if num_valid_tracks == 0:
            return JSONResponse(status_code=400, content={"error": "No valid (English) tracks processed"})

        # ----- aggregate user vectors -----
        avg_emotion_vec = total_emotion_vec / num_valid_tracks

        # SBERT-encode all lyrics and average to get the user's "lyrics/context" vector
        lyrics_vectors = sbert_model.encode(collected_lyrics)
        avg_lyrics_vec = np.mean(lyrics_vectors, axis=0)

        # ----- optional bias: favorite / selected movies -----
        if selected_titles:
            selected_df = df_movies[df_movies["title"].isin(selected_titles)]
            if not selected_df.empty:
                selected_emotion_vec = selected_df[emotion_cols].mean().values
                selected_synopsis_vec = np.mean(np.vstack(selected_df["synopsis_embedding"]), axis=0)

                
                avg_emotion_vec = 0.6 * avg_emotion_vec + 0.4 * selected_emotion_vec
                avg_lyrics_vec = 0.6 * avg_lyrics_vec + 0.4 * selected_synopsis_vec

        # ----- score against movies (exclude already selected) -----
        df_filtered = df_movies[~df_movies["title"].isin(selected_titles)]
        sim_synopsis = cosine_similarity([avg_lyrics_vec], np.vstack(df_filtered["synopsis_embedding"])).flatten()
        sim_emotion  = cosine_similarity([avg_emotion_vec], df_filtered[emotion_cols].values).flatten()

        
        final_scores = alpha * sim_emotion + (1 - alpha) * sim_synopsis

        top_indices = final_scores.argsort()[::-1][:5]
        top_recs = df_filtered.iloc[top_indices].copy()
        top_recs["semantic_score"] = sim_synopsis[top_indices]
        top_recs["emotion_score"]  = sim_emotion[top_indices]
        top_recs["final_score"]    = final_scores[top_indices]

        return JSONResponse(content={
            "alpha": alpha,
            "ensemble": dict(zip(emotion_cols, avg_emotion_vec.tolist())),
            "recommendations": top_recs[
                ["title", "poster_url", *emotion_cols, "semantic_score", "emotion_score", "final_score"]
            ].to_dict(orient="records")
        })

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})



@app.get("/movies")
async def get_movie_list():
    movies = df_movies[["title", "poster_url"]].dropna().drop_duplicates()
    return movies.to_dict(orient="records")

@app.post("/predict_raw")
async def predict_raw(track_title: str = Form(...), artist_name: str = Form(...)):
    """
    Returns raw model outputs so clients can sweep any ensemble weights offline.
    """
    key = f"{track_title}::{artist_name}".lower()
    if key in PRED_CACHE:
        return JSONResponse(content=PRED_CACHE[key])

    audio_path = None
    try:
        # get lyrics
        lyrics = get_lyrics_from_genius(track_title, artist_name)
        if not lyrics:
            return JSONResponse(status_code=404, content={"error": "Lyrics not found"})

        # download + predict audio
        file_id = str(uuid.uuid4())
        audio_path = download_audio_youtube(f"{track_title} {artist_name}", f"temp_{file_id}")
        audio_pred = predict_audio_emotion(audio_path)

        # predict lyrics
        lyrics_pred = predict_lyrics_emotion(lyrics)

        payload = {
            "title": track_title,
            "artist": artist_name,
            "audio_pred": audio_pred,     # dict: angry/happy/relaxed/sad
            "lyrics_pred": lyrics_pred,   # dict: angry/happy/relaxed/sad
        }
        PRED_CACHE[key] = payload
        return JSONResponse(content=payload)

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

    finally:
        if audio_path and os.path.exists(audio_path):
            try: os.remove(audio_path)
            except: pass

@app.post("/filter_english_tracks")
async def filter_english_tracks(tracks: List[TrackIn]) -> List[TrackOut]:
    """Return which of the provided tracks have English lyrics (using Genius + langdetect)."""
    result: List[TrackOut] = []
    for t in tracks:
        key = f"{t.title.strip()}::{t.artist.strip()}".lower()
        try:
            if key in LANG_CACHE:
                ok = LANG_CACHE[key]
            else:
                lyrics = get_lyrics_from_genius(t.title, t.artist)
                if not lyrics:
                    result.append(TrackOut(**t.dict(), is_english=False, reason="no_lyrics"))
                    LANG_CACHE[key] = False
                    continue
                ok = is_english_text(lyrics, min_prob=0.80)
                LANG_CACHE[key] = ok
            result.append(TrackOut(**t.dict(), is_english=ok, reason=None if ok else "non_english"))
        except Exception as e:
            result.append(TrackOut(**t.dict(), is_english=False, reason=str(e)))
    return result