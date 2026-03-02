import pandas as pd
import re

# ================================
# 1. Path Configuration
# ================================
VIDEO_FEATURE_PATH = r"D:\destop\Multimodal-Emotion-Analysis-Using-Attention-Based-Neural-Networks-main\features\train_features\video_features(train).xlsx"
MELD_CSV_PATH = r"D:\destop\MELD.Raw\train_sent_emo.csv"   # train / dev / test 对应替换
OUTPUT_PATH = "features/train_features/video_features_with_emotion(train).xlsx"

# ================================
# 2. Load Source Files (READ ONLY)
# ================================
print("Loading source files (read-only)...")

video_df_src = pd.read_excel(VIDEO_FEATURE_PATH)
meld_df_src = pd.read_csv(MELD_CSV_PATH)

# ================================
# 3. Create Working Copies
# ================================
video_df = video_df_src.copy()
meld_df = meld_df_src.copy()

# ================================
# 4. Parse Dialogue_ID & Utterance_ID
# ================================
def parse_filename(filename):
    """
    dia0_utt1.mp4 -> Dialogue_ID=0, Utterance_ID=1
    """
    match = re.match(r"dia(\d+)_utt(\d+)\.mp4", filename)
    if match:
        return int(match.group(1)), int(match.group(2))
    return None, None


video_df[["Dialogue_ID", "Utterance_ID"]] = video_df["File Name"].apply(
    lambda x: pd.Series(parse_filename(x))
)

print("Parsed Dialogue_ID and Utterance_ID from File Name.")

# ================================
# 5. Select Needed Columns from MELD
# ================================
meld_df = meld_df[["Dialogue_ID", "Utterance_ID", "Emotion"]]

# ================================
# 6. Merge
# ================================
merged_df = pd.merge(
    video_df,
    meld_df,
    on=["Dialogue_ID", "Utterance_ID"],
    how="left"
)

missing = merged_df["Emotion"].isna().sum()
print(f"Missing emotion labels: {missing}")

# ================================
# 7. Final Dataset
# ================================
final_df = merged_df.drop(columns=["Dialogue_ID", "Utterance_ID"])

# ================================
# 8. Save New File
# ================================
final_df.to_excel(OUTPUT_PATH, index=False)

print(f"New dataset saved to: {OUTPUT_PATH}")
print("Original files were NOT modified.")
