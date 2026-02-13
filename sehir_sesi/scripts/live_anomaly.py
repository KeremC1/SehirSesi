import sounddevice as sd
import numpy as np
import librosa
import tensorflow as tf
import soundfile as sf
import os
from datetime import datetime
import matplotlib.pyplot as plt

# ==============================
# 🔧 Ayarlar
# ==============================
MODEL_PATH = r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\models\autoencoder_citysound_v2.h5"
SAMPLE_RATE = 22050
DURATION = 10.0  # saniye
THRESHOLD = 0.08  # şehir ortamı için toleranslı eşik
SAVE_PATH = r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\recordings"

# RMS aralıkları
RMS_NORMAL_MIN = 0.005     # bu değerin altı sessiz ortam
RMS_NORMAL_MAX = 0.03      # bu değerin üstü anormal enerji (patlama, çığlık vb.)

# ==============================
# 🎯 Yardımcı fonksiyonlar
# ==============================
def extract_mel(y, sr):
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = mel_db / 255.0
    mel_db = np.expand_dims(mel_db, axis=(0, -1))
    return mel_db

def save_audio(y, sr, mse, status):
    os.makedirs(SAVE_PATH, exist_ok=True)
    filename = f"record_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{status}_{mse:.4f}.wav"
    filepath = os.path.join(SAVE_PATH, filename)
    sf.write(filepath, y, sr)
    print(f"💾 Ses kaydedildi: {filepath}")

# ==============================
# 🚀 Ana döngü
# ==============================
print("🎧 Mikrofon dinleniyor... (Konuş veya ses çıkar, Ctrl+C ile durdur)")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

while True:
    try:
        print("\n🎙️ 10 saniyelik ses kaydediliyor...")
        audio = sd.rec(int(SAMPLE_RATE * DURATION), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
        sd.wait()

        y = audio.flatten()
        mel = extract_mel(y, SAMPLE_RATE)

        # 🔹 RMS (enerji) hesapla
        rms = np.sqrt(np.mean(y ** 2))
        print(f"📊 RMS Enerji: {rms:.5f}")

        # 🔹 Frekans analizi (yüksek frekans bileşenlerini kontrol et)
        S = np.abs(librosa.stft(y))
        freqs = librosa.fft_frequencies(sr=SAMPLE_RATE)
        high_energy = np.mean(S[(freqs > 6000) & (freqs < 12000)])
        print(f"🎵 Yüksek frekans enerjisi: {high_energy:.5f}")

        # 🔹 Model tahmini
        reconstructed = model.predict(mel)

        # 🔹 Boyut farkını eşitle
        min_len = min(mel.shape[2], reconstructed.shape[2])
        mse = np.mean(np.square(mel[:, :, :min_len, :] - reconstructed[:, :, :min_len, :]))

        print(f"🔹 MSE: {mse:.6f} | Threshold: {THRESHOLD}")

        # 🔹 Kombine karar mekanizması
        if (mse > THRESHOLD and (rms > RMS_NORMAL_MAX or high_energy > 0.01)):
            print("🚨 ANOMALİ ALGILANDI! (yüksek enerji/frekans)")
            save_audio(y, SAMPLE_RATE, mse, "anomaly")

        elif RMS_NORMAL_MIN <= rms <= RMS_NORMAL_MAX and mse <= THRESHOLD:
            print("✅ Normal şehir sesi.")
            save_audio(y, SAMPLE_RATE, mse, "normal")

        else:
            print("🔸 Düşük enerji/sessiz ortam – normal kabul edildi.")
            save_audio(y, SAMPLE_RATE, mse, "quiet")

        # 🔹 Görsel (isteğe bağlı)
        plt.figure(figsize=(6, 3))
        plt.title(f"Son Ses - {'ANOMALİ' if mse > THRESHOLD else 'Normal/Sessiz'}")
        plt.imshow(mel[0, :, :, 0].T, origin='lower', aspect='auto')
        plt.pause(0.01)
        plt.close()

    except KeyboardInterrupt:
        print("\n🛑 Dinleme durduruldu.")
        break
