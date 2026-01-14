# predict_audio_emotion.py
import sys

import librosa
import numpy as np
import torch

from app.emotion_utils import load_audio_model


def predict_single(audio_path):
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
    model = load_audio_model()
    with torch.no_grad():
        out = model(x).numpy().flatten()

    return {
        "happy": float(out[0]),
        "angry": float(out[1]),
        "sad": float(out[2]),
        "relaxed": float(out[3])
    }

if __name__ == "__main__":
    audio_file = sys.argv[1]
    result = predict_single(audio_file)
    print("🎧 Emotion Prediction:", result)
