# app/predict_lyrics.py
import torch

from app.emotion_utils import load_lyrics_model

lyrics_model, tokenizer = load_lyrics_model()

def predict_lyrics_emotion(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        output = lyrics_model(**inputs).logits
        probs = torch.nn.functional.softmax(output, dim=1).squeeze().numpy()

    return {
        "angry": float(probs[0]),
        "happy": float(probs[1]),
        "relaxed": float(probs[2]),
        "sad": float(probs[3])
    }
