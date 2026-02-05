import torch
import torch.nn as nn
import librosa
import numpy as np

# -------- EXACT TRAINED MODEL --------
class VoiceClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(240, 128),   # <-- IMPORTANT
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.net(x)

# -------- LOAD MODEL --------
MODEL_PATH = "models/voice_detector_model.pth"
DEVICE = torch.device("cpu")

model = VoiceClassifier()
state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state_dict)
model.eval()

# -------- FEATURE EXTRACTION --------
def extract_features(audio_path):
    y, sr = librosa.load(audio_path, sr=16000)

    # SAME MFCC SETTINGS AS TRAINING
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=40,
        n_fft=512,
        hop_length=256
    )

    # Take first 6 frames → 40 × 6 = 240
    if mfcc.shape[1] < 6:
        mfcc = np.pad(mfcc, ((0, 0), (0, 6 - mfcc.shape[1])))

    mfcc = mfcc[:, :6]
    features = mfcc.flatten()
    return features

# -------- PREDICTION --------
def predict_audio(audio_path):
    features = extract_features(audio_path)
    features = torch.tensor(features, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        output = model(features)
        probs = torch.softmax(output, dim=1)
        confidence, pred = torch.max(probs, 1)

    label = "HUMAN" if pred.item() == 0 else "AI_GENERATED"
    return label, confidence.item()