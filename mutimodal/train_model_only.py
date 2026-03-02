import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
import os

# =====================================================
# 1. Load Data
# =====================================================
def load_data(excel_path):
    df = pd.read_excel(excel_path)

    def parse_array(x):
        return np.array(x.strip('[]').split(', '), dtype=np.float32)

    V1 = torch.stack([torch.tensor(parse_array(x)) for x in df['V1']])
    V3 = torch.stack([torch.tensor(parse_array(x)) for x in df['V3']])
    V4 = torch.stack([torch.tensor(parse_array(x)) for x in df['V4']])
    A2 = torch.stack([torch.tensor(parse_array(x)) for x in df['A2']])

    label_mapping = {
        'anger': 0, 'disgust': 1, 'sadness': 2,
        'joy': 3, 'neutral': 4, 'surprise': 5, 'fear': 6
    }

    Labels = torch.tensor(df['Emotion'].map(label_mapping).values).long()
    valid_mask = Labels >= 0

    return (
        V1[valid_mask],
        V3[valid_mask],
        V4[valid_mask],
        A2[valid_mask],
        Labels[valid_mask]
    )

# =====================================================
# 2. Model Definition (无文本)
# =====================================================
class EmotionAnalysisModel(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256, num_layers=1, num_heads=8, num_classes=7):
        super().__init__()

        self.alpha1 = nn.Parameter(torch.ones(input_dim))
        self.alpha2 = nn.Parameter(torch.ones(input_dim))
        self.alpha3 = nn.Parameter(torch.ones(input_dim))

        self.project_V3 = nn.Linear(25, input_dim)
        self.project_V4 = nn.Linear(25, input_dim)

        self.bilstm_voice = nn.LSTM(input_dim, hidden_dim, num_layers,
                                    batch_first=True, bidirectional=True)
        self.bilstm_video = nn.LSTM(input_dim, hidden_dim, num_layers,
                                    batch_first=True, bidirectional=True)

        self.attention = nn.MultiheadAttention(hidden_dim * 2, num_heads, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, V1, V3, V4, A2):
        V3p = self.project_V3(V3)
        V4p = self.project_V4(V4)
        voice = V1 * self.alpha1 + V3p * self.alpha2 + V4p * self.alpha3

        F_voice, _ = self.bilstm_voice(voice.unsqueeze(1))
        F_video, _ = self.bilstm_video(A2.unsqueeze(1))

        fused = torch.cat([F_voice, F_video], dim=1)
        attn_out, _ = self.attention(fused, fused, fused)

        return self.fc(attn_out[:, -1, :])

# =====================================================
# 3. Train
# =====================================================
def train(model, data, epochs=1000):
    V1, V3, V4, A2, Labels = data
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        logits = model(V1, V3, V4, A2)
        loss = criterion(logits, Labels)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}/{epochs}, Loss={loss.item():.4f}")

# =====================================================
# 4. Main
# =====================================================
if __name__ == "__main__":
    TRAIN_EXCEL = r"D:\destop\Multimodal-Emotion-Analysis-Using-Attention-Based-Neural-Networks-main\features\train_features\multimodal_features_final(train).xlsx"

    data = load_data(TRAIN_EXCEL)
    model = EmotionAnalysisModel()

    start = time.time()
    train(model, data)
    print(f"Training finished in {time.time()-start:.2f}s")

    torch.save(model.state_dict(), "emotion_analysis_model_1000.pth")
    print("Model saved: emotion_analysis_model.pth")
