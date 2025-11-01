import torch
import numpy as np
from utils import extract_features
from train import AudioJudgeModel

LABELS = {0: "Good", 1: "Average", 2: "Poor"}

model = AudioJudgeModel()
model.load_state_dict(torch.load("model/audio_judge_model.pth"))
model.eval()

file_path = "data/sample_test.wav"  # your test audio
features = extract_features(file_path)
features = torch.tensor(features, dtype=torch.float32).unsqueeze(0)

with torch.no_grad():
    output = model(features)
    predicted = torch.argmax(output, dim=1).item()

print(f"🏅 Judged Performance: {LABELS[predicted]}")
