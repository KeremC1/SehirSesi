import librosa
import numpy as np
import os
from tqdm import tqdm

# Ses dosyalarının listesi
with open(r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\data\normal_files.txt", "r") as f:
    file_paths = [line.strip() for line in f.readlines()]

# Spektrogramların kaydedileceği klasör
output_dir = r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\data\spectrograms"
os.makedirs(output_dir, exist_ok=True)

def extract_mel_spectrogram(file_path, n_mels=128):
    try:
        y, sr = librosa.load(file_path, duration=3, sr=None)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = np.resize(mel_db, (128, 128))  # sabit boyut
        return mel_db
    except Exception as e:
        print(f"Hata oluştu: {file_path} - {e}")
        return None

spectrograms = []

for file_path in tqdm(file_paths, desc="Spektrogram üretiliyor"):
    mel = extract_mel_spectrogram(file_path)
    if mel is not None:
        spectrograms.append(mel)

X = np.array(spectrograms)
np.save(r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\data\X_train.npy", X)

print(f"\n✅ Toplam {len(X)} spektrogram kaydedildi.")
print("Dosya yolu:", r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\data\X_train.npy")
