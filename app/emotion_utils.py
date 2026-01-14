# app/emotion_utils.py
import os

import gdown
import numpy as np
import torch
import torch.nn as nn
from transformers import (DistilBertForSequenceClassification,
                          DistilBertTokenizer)


#  Define matching class
class AudioClassifier(nn.Module):
    def __init__(self, input_dim=54):
        super(AudioClassifier, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),                    # index 1
            nn.Linear(128, 64),
            nn.ReLU(),                    # index 3
            nn.Linear(64, 4),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        return self.net(x)
# Updated loader using the correct class
def load_audio_model(path="librosa_audio_model_v2.pth", input_dim=54):
    model = AudioClassifier(input_dim)
    state_dict = torch.load(path, map_location=torch.device("cpu"))

    # Remove this check now since keys already match
    model.load_state_dict(state_dict)
    model.eval()
    return model


# === Lyrics model loader ===
def load_lyrics_model(path="lyrics_model", model_file="model.safetensors"):
    # If model file doesn't exist, download from Google Drive
    if not os.path.exists(path):
        os.makedirs(path)  # Create the directory if it doesn't exist
    
    model_path = os.path.join(path, model_file)
    
    # Check if model file already exists, if not, download it from Google Drive
    if not os.path.isfile(model_path):
        print(f"Downloading {model_file} from Google Drive...")
        file_id = "1QN7fBuziWe_m5AugS6BVvdleNADoxYkP"  # File ID extracted from your Google Drive link
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, model_path, quiet=False)
        print("Download complete.")
    
    # Load the model and tokenizer
    model = DistilBertForSequenceClassification.from_pretrained(path)
    tokenizer = DistilBertTokenizer.from_pretrained(path)
    model.eval()
    return model, tokenizer

# === Combine predictions ===
def combine_predictions(audio_vec, lyrics_vec, audio_weight=0.2):
    lyrics_weight = 1 - audio_weight  
    return {
        k: float(audio_vec[k] * audio_weight + lyrics_vec[k] * lyrics_weight)
        for k in audio_vec
    }
    
