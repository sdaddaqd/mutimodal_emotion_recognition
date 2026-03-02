import pandas as pd
import torch
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize
from itertools import cycle

# =====================================================
# 1. Model Definition (必须与训练一致)
# =====================================================
class EmotionAnalysisModel(torch.nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256, num_layers=1, num_heads=8, num_classes=7):
        super().__init__()

        self.alpha1 = torch.nn.Parameter(torch.ones(input_dim))
        self.alpha2 = torch.nn.Parameter(torch.ones(input_dim))
        self.alpha3 = torch.nn.Parameter(torch.ones(input_dim))

        self.project_V3 = torch.nn.Linear(25, input_dim)
        self.project_V4 = torch.nn.Linear(25, input_dim)

        self.bilstm_voice = torch.nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True
        )
        self.bilstm_video = torch.nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True
        )

        self.attention = torch.nn.MultiheadAttention(
            hidden_dim * 2, num_heads, batch_first=True
        )
        self.fc = torch.nn.Linear(hidden_dim * 2, num_classes)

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
# 2. Test Function (指定 Excel 行区间)
# =====================================================
def test_rows(
    excel_path,
    model_path,
    start_row,
    end_row,
    save_dir="evaluation_results"
):
    os.makedirs(save_dir, exist_ok=True)

    print(f"Testing rows [{start_row}:{end_row}] from {excel_path}")

    df = pd.read_excel(excel_path).iloc[start_row:end_row]

    # ---------- 过滤 Emotion = NaN ----------
    before = len(df)
    df = df[df['Emotion'].notna()].reset_index(drop=True)
    after = len(df)
    print(f"Removed {before - after} samples with missing Emotion label.")

    def parse(x):
        return np.array(x.strip('[]').split(', '), dtype=np.float32)

    V1 = torch.tensor(np.stack(df['V1'].apply(parse)))
    V3 = torch.tensor(np.stack(df['V3'].apply(parse)))
    V4 = torch.tensor(np.stack(df['V4'].apply(parse)))
    A2 = torch.tensor(np.stack(df['A2'].apply(parse)))

    label_mapping = {
        'anger': 0, 'disgust': 1, 'sadness': 2,
        'joy': 3, 'neutral': 4, 'surprise': 5, 'fear': 6
    }
    reverse_mapping = {v: k for k, v in label_mapping.items()}
    emotion_names = [reverse_mapping[i] for i in range(7)]

    y_true = torch.tensor(df['Emotion'].map(label_mapping).values)

    # Load model
    model = EmotionAnalysisModel()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    with torch.no_grad():
        logits = model(V1, V3, V4, A2)
        probs = torch.softmax(logits, dim=1)
        y_pred = torch.argmax(probs, dim=1)

    y_true_np = y_true.numpy()
    y_pred_np = y_pred.numpy()
    y_prob_np = probs.numpy()

    # =====================================================
    # 3. Metrics
    # =====================================================
    acc = accuracy_score(y_true_np, y_pred_np)
    prec = precision_score(y_true_np, y_pred_np, average='macro', zero_division=0)
    rec = recall_score(y_true_np, y_pred_np, average='macro', zero_division=0)
    f1 = f1_score(y_true_np, y_pred_np, average='macro', zero_division=0)

    print("\nEvaluation Metrics")
    print("------------------")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")

    with open(os.path.join(save_dir, "metrics.txt"), "w") as f:
        f.write(f"Accuracy : {acc:.4f}\n")
        f.write(f"Precision: {prec:.4f}\n")
        f.write(f"Recall   : {rec:.4f}\n")
        f.write(f"F1-score : {f1:.4f}\n")

    # =====================================================
    # 4. Confusion Matrix
    # =====================================================
    cm = confusion_matrix(y_true_np, y_pred_np)
    cm_df = pd.DataFrame(cm, index=emotion_names, columns=emotion_names)
    cm_df.to_csv(os.path.join(save_dir, "confusion_matrix.csv"))

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=300)
    plt.close()

    # =====================================================
    # 5. Classification Report
    # =====================================================
    report = classification_report(
        y_true_np,
        y_pred_np,
        target_names=emotion_names,
        zero_division=0
    )
    with open(os.path.join(save_dir, "classification_report.txt"), "w") as f:
        f.write(report)

    # =====================================================
    # 6. ROC Curve & AUC (One-vs-Rest)
    # =====================================================
    y_true_bin = label_binarize(y_true_np, classes=list(range(7)))

    fpr, tpr, roc_auc = {}, {}, {}

    for i in range(7):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_prob_np[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    plt.figure(figsize=(8, 6))
    colors = cycle(['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink'])

    for i, color in zip(range(7), colors):
        plt.plot(
            fpr[i], tpr[i], color=color, lw=2,
            label=f"{emotion_names[i]} (AUC={roc_auc[i]:.3f})"
        )

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves for Each Emotion (OvR)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "roc_curves.png"), dpi=300)
    plt.close()

    # Save AUC table
    auc_df = pd.DataFrame({
        "Emotion": emotion_names,
        "AUC": [roc_auc[i] for i in range(7)]
    })
    auc_df.to_csv(os.path.join(save_dir, "auc_per_emotion.csv"), index=False)

    print("ROC curves & AUC saved.")

    return y_pred_np


# =====================================================
# Example usage
# =====================================================
if __name__ == "__main__":
    test_rows(
        excel_path=r"D:\destop\Multimodal-Emotion-Analysis-Using-Attention-Based-Neural-Networks-main\features\test_features\multimodal_features_final.xlsx",
        model_path="emotion_analysis_model.pth",
        start_row=0,
        end_row=1000,
        save_dir="evaluation_results"
    )
