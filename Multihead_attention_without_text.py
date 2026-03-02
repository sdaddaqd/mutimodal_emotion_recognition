# Required libraries
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import time
import os
from itertools import cycle


# =====================================================
# 1. Load Data (NO TEXT FEATURE)
# =====================================================
def load_data(excel_path):
    print("Loading data...")
    df = pd.read_excel(excel_path)

    # ===== 新增：丢弃 emotion 为空的样本 =====
    before = len(df)
    df = df[df['Emotion'].notna()].reset_index(drop=True)
    after = len(df)
    print(f"Dropped {before - after} samples with missing Emotion labels.")

    def parse_array(x):
        return np.array(x.strip('[]').split(', '), dtype=np.float32)

    V1 = torch.stack([torch.tensor(parse_array(x)) for x in df['V1']])
    V3 = torch.stack([torch.tensor(parse_array(x)) for x in df['V3']])
    V4 = torch.stack([torch.tensor(parse_array(x)) for x in df['V4']])
    A2 = torch.stack([torch.tensor(parse_array(x)) for x in df['A2']])

    label_mapping = {
        'anger': 0,
        'disgust': 1,
        'sadness': 2,
        'joy': 3,
        'neutral': 4,
        'surprise': 5,
        'fear': 6
    }

    Labels = torch.tensor(df['Emotion'].map(label_mapping).values).long()
    print("Data loaded successfully.")
    return V1, V3, V4, A2, Labels, label_mapping


# =====================================================
# 2. Emotion Analysis Model (Audio + Video)
# =====================================================
class EmotionAnalysisModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_heads, num_classes):
        super(EmotionAnalysisModel, self).__init__()

        self.alpha1 = nn.Parameter(torch.rand(input_dim))
        self.alpha2 = nn.Parameter(torch.rand(input_dim))
        self.alpha3 = nn.Parameter(torch.rand(input_dim))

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

        self.multihead_attention = nn.MultiheadAttention(
            hidden_dim * 2, num_heads, batch_first=True
        )

        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, V1, V3, V4, A2):
        V3_proj = self.project_V3(V3)
        V4_proj = self.project_V4(V4)

        V_audio = V1 * self.alpha1 + V3_proj * self.alpha2 + V4_proj * self.alpha3

        F_audio, _ = self.bilstm_voice(V_audio.unsqueeze(1))
        F_video, _ = self.bilstm_video(A2.unsqueeze(1))

        combined_features = torch.cat((F_audio, F_video), dim=1)

        attn_output, _ = self.multihead_attention(
            combined_features,
            combined_features,
            combined_features
        )

        logits = self.fc(attn_output[:, -1, :])
        return logits


# =====================================================
# 3. Training Function
# =====================================================
def train_model(model, features, labels, epochs=500):
    print("Starting training...")
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    V1, V3, V4, A2 = features
    model.train()
    train_losses = []

    for epoch in range(epochs):
        optimizer.zero_grad()
        output = model(V1, V3, V4, A2)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())
        if epoch % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss.item():.4f}")

    print("Training completed.")
    return train_losses


# =====================================================
# 4. Feature Extraction for SVM
# =====================================================
def extract_features(model, V1, V3, V4, A2):
    print("Extracting features for SVM...")
    model.eval()

    with torch.no_grad():
        V3_proj = model.project_V3(V3)
        V4_proj = model.project_V4(V4)
        V_audio = V1 * model.alpha1 + V3_proj * model.alpha2 + V4_proj * model.alpha3

        F_audio, _ = model.bilstm_voice(V_audio.unsqueeze(1))
        F_video, _ = model.bilstm_video(A2.unsqueeze(1))

        combined_features = torch.cat((F_audio, F_video), dim=1)
        attn_output, _ = model.multihead_attention(
            combined_features,
            combined_features,
            combined_features
        )

        return attn_output[:, -1, :]


# =====================================================
# 5. SVM Classifier
# =====================================================
def svm_classifier(features, labels):
    print("Training SVM classifier...")
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42
    )

    svm = SVC(kernel='rbf', C=1.0, class_weight='balanced', probability=True)
    svm.fit(X_train, y_train)

    y_pred = svm.predict(X_test)
    y_pred_proba = svm.predict_proba(X_test)
    return X_test, y_test, y_pred, y_pred_proba


# =====================================================
# 6. Main
# =====================================================
excel_path = r"D:\destop\Multimodal-Emotion-Analysis-Using-Attention-Based-Neural-Networks-main\features\train_features\multimodal_features_final(train).xlsx"

print("Starting the process...")
V1, V3, V4, A2, Labels, label_mapping = load_data(excel_path)

model = EmotionAnalysisModel(
    input_dim=512,
    hidden_dim=256,
    num_layers=1,
    num_heads=8,
    num_classes=7
)

start_time = time.time()
train_losses = train_model(model, (V1, V3, V4, A2), Labels)
end_time = time.time()

print(f"Training completed in {end_time - start_time:.2f} seconds")

features = extract_features(model, V1, V3, V4, A2).cpu().numpy()
labels = Labels.numpy()

X_test, y_test, y_pred, y_pred_proba = svm_classifier(features, labels)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

print(f"SVM Accuracy: {acc:.4f}")
print(f"SVM Precision: {prec:.4f}")
print(f"SVM Recall: {rec:.4f}")
print(f"SVM F1-Score: {f1:.4f}")

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.show()
