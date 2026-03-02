import pandas as pd

# ================================
# 1. Path Configuration
# ================================
AUDIO_PATH = r"D:\destop\Multimodal-Emotion-Analysis-Using-Attention-Based-Neural-Networks-main\features\train_features\audio_features_with_emotion(train).xlsx"
VIDEO_PATH = r"D:\destop\Multimodal-Emotion-Analysis-Using-Attention-Based-Neural-Networks-main\features\train_features\video_features_with_emotion(train).xlsx"
OUTPUT_PATH = r"features/train_features/multimodal_features_final(train).xlsx"

# ================================
# 2. Load Files (READ ONLY)
# ================================
print("Loading audio and video feature files...")

audio_df_src = pd.read_excel(AUDIO_PATH)
video_df_src = pd.read_excel(VIDEO_PATH)

# ================================
# 3. Create Working Copies
# ================================
audio_df = audio_df_src.copy()
video_df = video_df_src.copy()

# ================================
# 4. Keep Necessary Columns
# ================================
audio_df = audio_df[["File Name", "V1", "V3", "V4", "Emotion"]]
video_df = video_df[["File Name", "A2", "Emotion"]]

# ================================
# 5. Merge Audio & Video Features
# ================================
merged_df = pd.merge(
    audio_df,
    video_df,
    on=["File Name", "Emotion"],
    how="inner"   # 只保留 audio + video 都存在的样本
)

print(f"Final multimodal samples: {len(merged_df)}")

# ================================
# 6. Save Final Dataset
# ================================
merged_df.to_excel(OUTPUT_PATH, index=False)

print(f"Final multimodal feature file saved to: {OUTPUT_PATH}")
print("Audio & Video source files were NOT modified.")
