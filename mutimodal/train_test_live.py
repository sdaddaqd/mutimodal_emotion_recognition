import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
import os
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader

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
# 2. Model Definition（仅加入 Dropout）
# =====================================================
class EmotionAnalysisModel(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256, num_layers=1, num_heads=8, num_classes=7):
        super().__init__()

        self.alpha1 = nn.Parameter(torch.ones(input_dim))
        self.alpha2 = nn.Parameter(torch.ones(input_dim))
        self.alpha3 = nn.Parameter(torch.ones(input_dim))

        self.project_V3 = nn.Linear(25, input_dim)
        self.project_V4 = nn.Linear(25, input_dim)

        self.bilstm_voice = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True
        )
        self.bilstm_video = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True
        )

        self.attention = nn.MultiheadAttention(
            hidden_dim * 2, num_heads, batch_first=True
        )

        self.dropout = nn.Dropout(p=0.3)   # ⭐ 新增 Dropout
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, V1, V3, V4, A2):
        V3p = self.project_V3(V3)
        V4p = self.project_V4(V4)
        voice = V1 * self.alpha1 + V3p * self.alpha2 + V4p * self.alpha3

        F_voice, _ = self.bilstm_voice(voice.unsqueeze(1))
        F_video, _ = self.bilstm_video(A2.unsqueeze(1))

        fused = torch.cat([F_voice, F_video], dim=1)
        attn_out, _ = self.attention(fused, fused, fused)

        attn_out = self.dropout(attn_out)  # ⭐ Dropout

        return self.fc(attn_out[:, -1, :])

# =====================================================
# 3. Train + Validation（Mini-batch + 正则 + 梯度裁剪）
# =====================================================
def train_with_validation(
    model,
    train_data,
    val_data,
    epochs=1000,
    batch_size=32,
    save_dir="checkpoints"
):
    os.makedirs(save_dir, exist_ok=True)

    # -------- Dataset & DataLoader --------
    train_dataset = TensorDataset(*train_data)
    val_dataset   = TensorDataset(*val_data)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    # -------- Optimizer with Weight Decay --------
    optimizer = optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4   # ⭐ 正则项
    )

    criterion = nn.CrossEntropyLoss()

    train_losses, val_losses = [], []
    best_val_loss = float("inf")

    plt.ioff()  # 不弹窗
    fig, ax = plt.subplots()

    for epoch in range(1, epochs + 1):

        # =================== Train ===================
        model.train()
        train_loss_epoch = 0.0

        for V1, V3, V4, A2, Y in train_loader:
            optimizer.zero_grad()
            logits = model(V1, V3, V4, A2)
            loss = criterion(logits, Y)
            loss.backward()

            # ⭐ 梯度裁剪（防止 LSTM 梯度爆炸）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            train_loss_epoch += loss.item()

        train_loss_epoch /= len(train_loader)

        # ================= Validation =================
        model.eval()
        val_loss_epoch = 0.0
        with torch.no_grad():
            for V1, V3, V4, A2, Y in val_loader:
                logits = model(V1, V3, V4, A2)
                loss = criterion(logits, Y)
                val_loss_epoch += loss.item()

        val_loss_epoch /= len(val_loader)

        train_losses.append(train_loss_epoch)
        val_losses.append(val_loss_epoch)

        # ================= Plot =================
        ax.clear()
        ax.plot(train_losses, label="Train Loss")
        ax.plot(val_losses, label="Val Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.set_title("Training & Validation Loss")
        fig.savefig(os.path.join(save_dir, "loss_curve.png"), dpi=300)

        # ================= Logging =================
        if epoch % 10 == 0:
            print(
                f"Epoch [{epoch}/{epochs}] "
                f"Train: {train_loss_epoch:.4f} "
                f"Val: {val_loss_epoch:.4f}"
            )

        # ================= Save Best =================
        if epoch % 10 == 0 and val_loss_epoch < best_val_loss:
            best_val_loss = val_loss_epoch
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pth"))
            print(f"✔ Best model saved (Val Loss={best_val_loss:.4f})")

    plt.close()

# =====================================================
# 4. Main
# =====================================================
if __name__ == "__main__":

    TRAIN_EXCEL = r"D:\destop\Multimodal-Emotion-Analysis-Using-Attention-Based-Neural-Networks-main\features\train_features\multimodal_features_final(train).xlsx"
    VAL_EXCEL   = r"D:\destop\Multimodal-Emotion-Analysis-Using-Attention-Based-Neural-Networks-main\features\test_features\multimodal_features_final.xlsx"

    train_data = load_data(TRAIN_EXCEL)
    val_data   = load_data(VAL_EXCEL)

    model = EmotionAnalysisModel()

    start = time.time()
    train_with_validation(
        model,
        train_data,
        val_data,
        epochs=10000,
        batch_size=32,
        save_dir="checkpoints"
    )
    print(f"Training finished in {time.time() - start:.2f}s")
