# app/predict_audio.py
import librosa
import numpy as np
import torch

from app.emotion_utils import load_audio_model

audio_model = load_audio_model()

def predict_audio_emotion(audio_path):
    y_audio, sr = librosa.load(audio_path, sr=22050)

    mfcc = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=13)
    chroma = librosa.feature.chroma_stft(y=y_audio, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y_audio)
    centroid = librosa.feature.spectral_centroid(y=y_audio, sr=sr)

    features = np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1),
        chroma.mean(axis=1), chroma.std(axis=1),
        zcr.mean(axis=1), zcr.std(axis=1),
        centroid.mean(axis=1), centroid.std(axis=1),
    ])

    x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        out = audio_model(x).numpy().flatten()

    return {
    "angry": float(out[0]),
    "happy": float(out[1]),
    "relaxed": float(out[2]),
    "sad": float(out[3])
}
