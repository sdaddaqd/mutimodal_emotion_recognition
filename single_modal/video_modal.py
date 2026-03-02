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
# Load Data (Video Only)
# =====================================================
def load_data(excel_path):
    print("Loading data...")
    df = pd.read_excel(excel_path)

    # 去除空标签
    df = df[df['Emotion'].notna()].reset_index(drop=True)

    def parse_array(x):
        return np.array(x.strip('[]').split(', '), dtype=np.float32)

    # 只读取视频特征 A2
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
    return A2, Labels, label_mapping


# =====================================================
# Video-only Model
# =====================================================
class EmotionAnalysisModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_classes):
        super(EmotionAnalysisModel, self).__init__()

        self.bilstm_video = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, A2):

        # (batch, 1, feature_dim)
        F_video, _ = self.bilstm_video(A2.unsqueeze(1))

        logits = self.fc(F_video[:, -1, :])
        return logits


# =====================================================
# Training
# =====================================================
def train_model(model, features, labels, epochs=3000):
    print("Starting training...")
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    model.train()
    train_losses = []

    for epoch in range(epochs):
        optimizer.zero_grad()
        output = model(features)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

        if epoch % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

    print("Training completed.")
    return train_losses


# =====================================================
# Feature Extraction (for SVM)
# =====================================================
def extract_features(model, A2):
    print("Extracting features for SVM...")
    model.eval()

    with torch.no_grad():
        F_video, _ = model.bilstm_video(A2.unsqueeze(1))
        return F_video[:, -1, :]


# =====================================================
# SVM Classifier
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
A2, Labels, label_mapping = load_data(excel_path)

model = EmotionAnalysisModel(
    input_dim=512,   # 确保与你 A2 维度一致
    hidden_dim=256,
    num_layers=1,
    num_classes=7
)

print("Model initialized.")
print(A2.shape)

start_time = time.time()
train_losses = train_model(model, A2, Labels)
end_time = time.time()

print(f"Training completed in {end_time - start_time:.2f} seconds.")


# 提取特征
features = extract_features(model, A2).cpu().numpy()
labels = Labels.numpy()

# SVM
X_test, y_test, y_pred, y_pred_proba = svm_classifier(features, labels)

# 评估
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
plt.title('Confusion Matrix')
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
plt.title('ROC Curve')
plt.legend(loc="lower right")
plt.show()


# =====================================================
# 保存模型
# =====================================================
torch.save(model.state_dict(), 'video_only_model.pth')
model_size_bytes = os.path.getsize('video_only_model.pth')
model_size_mb = model_size_bytes / (1024 ** 2)

print(f"Model size on disk: {model_size_mb:.2f} MB")

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Number of trainable parameters: {trainable_params}")