# =====================================================
# Required libraries
# =====================================================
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
# Load Data (Voice Only)
# =====================================================
def load_data(excel_path):

    df = pd.read_excel(excel_path)
    df = df[df['Emotion'].notna()].reset_index(drop=True)

    def parse_array(x):
        return np.array(x.strip('[]').split(', '), dtype=np.float32)

    V1 = torch.stack([torch.tensor(parse_array(x)) for x in df['V1']])
    V3 = torch.stack([torch.tensor(parse_array(x)) for x in df['V3']])
    V4 = torch.stack([torch.tensor(parse_array(x)) for x in df['V4']])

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

    return V1, V3, V4, Labels, label_mapping


# =====================================================
# Unified Voice Model (Same as Video Structure)
# =====================================================
class UnifiedVoiceModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_classes):
        super(UnifiedVoiceModel, self).__init__()

        # 仅做线性投影，不做alpha融合
        self.project_V3 = nn.Linear(25, input_dim)
        self.project_V4 = nn.Linear(25, input_dim)

        self.bilstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, V1, V3, V4):

        V3_proj = self.project_V3(V3)
        V4_proj = self.project_V4(V4)

        # 简单平均融合（稳定）
        fused = (V1 + V3_proj + V4_proj) / 3

        # (batch, 1, feature_dim)
        F_voice, _ = self.bilstm(fused.unsqueeze(1))

        logits = self.fc(F_voice[:, -1, :])
        return logits


# =====================================================
# Training (保持和视频一致：整批训练)
# =====================================================
def train_model(model, V1, V3, V4, labels, epochs=3000):

    print("Starting training...")
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    model.train()
    train_losses = []

    for epoch in range(epochs):
        optimizer.zero_grad()

        output = model(V1, V3, V4)
        loss = criterion(output, labels)

        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

        if epoch % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

    print("Training completed.")
    return train_losses


# =====================================================
# Feature Extraction (和视频一致)
# =====================================================
def extract_features(model, V1, V3, V4):

    print("Extracting features for SVM...")
    model.eval()

    with torch.no_grad():

        V3_proj = model.project_V3(V3)
        V4_proj = model.project_V4(V4)

        fused = (V1 + V3_proj + V4_proj) / 3

        F_voice, _ = model.bilstm(fused.unsqueeze(1))

        return F_voice[:, -1, :]


# =====================================================
# SVM Classifier (完全一致)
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

    print("SVM training completed.")
    return X_test, y_test, y_pred, y_pred_proba


# =====================================================
# Main
# =====================================================
excel_path = r"D:\destop\Multimodal-Emotion-Analysis-Using-Attention-Based-Neural-Networks-main\features\train_features\multimodal_features_final(train).xlsx"

print("Starting the process...")
V1, V3, V4, Labels, label_mapping = load_data(excel_path)

print(V1.shape)   # 应为 [N, 512]

model = UnifiedVoiceModel(
    input_dim=512,
    hidden_dim=256,
    num_layers=1,
    num_classes=7
)

start_time = time.time()
train_losses = train_model(model, V1, V3, V4, Labels)
end_time = time.time()

print(f"Training completed in {end_time - start_time:.2f} seconds.")


# =====================================================
# Extract Features
# =====================================================
features = extract_features(model, V1, V3, V4).cpu().numpy()
labels = Labels.numpy()

X_test, y_test, y_pred, y_pred_proba = svm_classifier(features, labels)


# =====================================================
# Evaluation (和视频模态一致)
# =====================================================
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='macro')
rec = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')

print(f"SVM Accuracy: {acc:.4f}")
print(f"SVM Precision: {prec:.4f}")
print(f"SVM Recall: {rec:.4f}")
print(f"SVM F1-Score: {f1:.4f}")


# =====================================================
# Confusion Matrix
# =====================================================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - Voice Unified')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.show()


# =====================================================
# ROC Curve
# =====================================================
n_classes = 7
y_test_bin = label_binarize(y_test, classes=[*range(n_classes)])
fpr, tpr, roc_auc = {}, {}, {}

for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

plt.figure(figsize=(8, 6))
colors = cycle(['blue', 'red', 'green', 'yellow', 'orange', 'purple', 'brown'])

for i, color in zip(range(n_classes), colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
             label=f'Class {i} (AUC = {roc_auc[i]:0.2f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Voice Unified')
plt.legend(loc="lower right")
plt.show()


# =====================================================
# Save Model
# =====================================================
torch.save(model.state_dict(), 'voice_only_model.pth')

model_size_bytes = os.path.getsize('voice_unified_model.pth')
model_size_mb = model_size_bytes / (1024 ** 2)

print(f"Model size on disk: {model_size_mb:.2f} MB")

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Number of trainable parameters: {trainable_params}")