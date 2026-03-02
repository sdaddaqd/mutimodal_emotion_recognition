import os
import cv2
import torch
import pandas as pd
import numpy as np
from torchvision import models, transforms
from torch import nn

# =====================================================
# Paths
# =====================================================
video_samples_path = r"D:\destop\MELD.Raw\videos\train-1"
output_excel_path = r"features/video_features(train).xlsx"

# =====================================================
# Initialize ResNet-50
# =====================================================
print("Initializing ResNet-50 model...")
resnet50 = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
resnet50 = nn.Sequential(*list(resnet50.children())[:-1])
resnet50.eval()
print("ResNet-50 initialized.")

# =====================================================
# Image preprocessing
# =====================================================
preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# =====================================================
# LSTM Model
# =====================================================
class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h0 = torch.zeros(1, x.size(0), 512).to(x.device)
        c0 = torch.zeros(1, x.size(0), 512).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out


print("Initializing LSTM model...")
lstm_model = LSTMModel(
    input_dim=2048,
    hidden_dim=512,
    output_dim=512,
    num_layers=1
)
lstm_model.eval()
print("LSTM model initialized.")

# =====================================================
# Frame extraction
# =====================================================
def extract_frames(video_path, num_frames=10):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Video cannot be opened.")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        raise RuntimeError("Invalid frame count.")

    frame_indices = np.linspace(0, frame_count - 1, num_frames, dtype=int)

    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)

    cap.release()

    if len(frames) == 0:
        raise RuntimeError("No valid frames extracted.")

    return frames


# =====================================================
# Video processing
# =====================================================
def process_video(video_path, resnet_model, lstm_model):
    frames = extract_frames(video_path)
    frame_vectors = []

    for frame in frames:
        input_tensor = preprocess(frame).unsqueeze(0)
        with torch.no_grad():
            frame_vector = resnet_model(input_tensor).squeeze().numpy()
        frame_vectors.append(frame_vector)

    frame_tensor = torch.tensor(np.array(frame_vectors)).unsqueeze(0)
    with torch.no_grad():
        video_vector = lstm_model(frame_tensor).squeeze().numpy()

    return video_vector


# =====================================================
# Main Processing Loop with Progress & Skip Broken Files
# =====================================================
video_files = [f for f in os.listdir(video_samples_path) if f.endswith(".mp4")]
total_videos = len(video_files)

print(f"\nFound {total_videos} video files.")
print("Starting video feature extraction...\n")

data = []

for idx, video_file in enumerate(video_files, start=1):
    print(f"[{idx}/{total_videos}] Processing: {video_file}")

    video_path = os.path.join(video_samples_path, video_file)

    try:
        A2 = process_video(video_path, resnet50, lstm_model)

        data.append({
            "File Name": video_file,
            "A2": A2.tolist()
        })

        print(f"[{idx}/{total_videos}] Finished: {video_file}\n")

    except Exception as e:
        print(f"[{idx}/{total_videos}] ⚠️ Skipped (corrupted or unreadable): {video_file}")
        print(f"Reason: {e}\n")
        continue

print("All videos processed.")

# =====================================================
# Save to Excel
# =====================================================
print("Saving features to Excel...")

for item in data:
    item["A2"] = str(item["A2"])

df = pd.DataFrame(data)
df.to_excel(output_excel_path, index=False)

print("Video feature extraction completed successfully.")
print(f"Features saved to: {output_excel_path}")
