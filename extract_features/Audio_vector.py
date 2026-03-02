import os
import pandas as pd
import numpy as np
import torch
import torchaudio
from transformers import Wav2Vec2Processor, Wav2Vec2Model
from torchaudio.transforms import Resample, MFCC
import librosa

# Define paths
video_samples_path = r"D:\destop\MELD.Raw\videos\train-1"
output_excel_path = r"features/audio_features(train).xlsx"

# Initialize Wav2Vec2 processor and model
voice_processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
voice_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h").eval()


# Function to extract audio from video
def extract_audio_from_video(video_path):
    audio_path = video_path.replace('.mp4', '.wav')
    command = f"ffmpeg -i \"{video_path}\" -q:a 0 -map a \"{audio_path}\" -y"
    os.system(command)
    return audio_path


# V1 vector (voice embedding) 1x512
def extract_voice_embeddings(audio_path, processor, model):
    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    waveform = torch.tensor(y).unsqueeze(0)

    input_values = processor(
        waveform.squeeze(),
        return_tensors="pt",
        sampling_rate=16000
    ).input_values

    with torch.no_grad():
        hidden_states = model(input_values).last_hidden_state

    embeddings = hidden_states.mean(dim=1)
    return embeddings.squeeze().numpy()[:512]


# def extract_voice_embeddings(audio_path, processor, model):
#     waveform, sample_rate = torchaudio.load(audio_path)
#     if waveform.shape[0] > 1:
#         waveform = waveform.mean(dim=0, keepdim=True)
#     if sample_rate != 16000:
#         resampler = Resample(orig_freq=sample_rate, new_freq=16000)
#         waveform = resampler(waveform)
#     input_values = processor(waveform.squeeze(), return_tensors="pt", sampling_rate=16000).input_values
#     with torch.no_grad():
#         hidden_states = model(input_values).last_hidden_state
#     embeddings = hidden_states.mean(dim=1)
#     return embeddings.squeeze().numpy()[:512]

# V3 vector (MFCCS) 1x25
def extract_mfccs(audio_path, n_mfcc=25):
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = mfcc.mean(axis=1)
    return mfcc_mean[:25]


# def extract_mfccs(audio_path, n_mfcc=25):
#     waveform, sample_rate = torchaudio.load(audio_path)
#     if waveform.shape[0] > 1:
#         waveform = waveform.mean(dim=0, keepdim=True)
#     mfcc_transform = MFCC(sample_rate=sample_rate, n_mfcc=n_mfcc)
#     mfcc = mfcc_transform(waveform).mean(dim=2).squeeze()
#     return mfcc.numpy()[:25]

# V4 vector (spectral centroid, zero cross rate, pitch, RMS energy, and tempo) 1x25
def extract_combined_features(audio_path):
    y, sr = librosa.load(audio_path, mono=True)
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    zero_crossing_rate = librosa.feature.zero_crossing_rate(y=y).mean()
    rms = librosa.feature.rms(y=y).mean()
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
    pitch = np.mean(pitches[pitches > 0])
    feature_vector = np.array([spectral_centroid, zero_crossing_rate, rms, tempo, pitch])
    feature_matrix = np.tile(feature_vector, (5, 1))
    flattened_features = feature_matrix.flatten()
    return flattened_features[:25]


# Process videos and store features
data = []
for video_file in os.listdir(video_samples_path):
    if video_file.endswith(".mp4"):
        video_path = os.path.join(video_samples_path, video_file)
        # ===================== 新增忽略逻辑开始 =====================
        # 校验原始视频文件是否存在
        if not os.path.exists(video_path):
            print(f"跳过：视频文件不存在 {video_file}")
            continue
        # ===================== 新增忽略逻辑结束 =====================

        audio_path = extract_audio_from_video(video_path)
        # ===================== 新增忽略逻辑开始 =====================
        # 校验FFmpeg转换后的音频文件是否生成成功
        if not os.path.exists(audio_path):
            print(f"跳过：音频提取失败 {video_file}，未生成WAV文件")
            continue
        # 捕获音频处理过程中的所有异常，跳过损坏文件
        try:
            # ===================== 新增忽略逻辑结束 =====================
            V1 = extract_voice_embeddings(audio_path, voice_processor, voice_model)
            V3 = extract_mfccs(audio_path)
            V4 = extract_combined_features(audio_path)

            data.append({
                "File Name": video_file,
                "V1": V1.tolist(),
                "V3": V3.tolist(),
                "V4": V4.tolist()
            })
        # ===================== 新增忽略逻辑开始 =====================
        except Exception as e:
            print(f"跳过：处理 {video_file} 时发生错误，错误信息：{str(e)}")
            # 可选：删除无效的wav文件，清理冗余文件
            if os.path.exists(audio_path):
                os.remove(audio_path)
        # ===================== 新增忽略逻辑结束 =====================

# Convert lists to strings for Excel compatibility
for item in data:
    item["V1"] = str(item["V1"])
    item["V3"] = str(item["V3"])
    item["V4"] = str(item["V4"])

# Save to Excel
df = pd.DataFrame(data)
df.to_excel(output_excel_path, index=False)

print("Audio feature extraction and saving to Excel completed.")