import os
import librosa
import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# ==============================
# 🔧 Ayarlar
# ==============================
MODEL_PATH = r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\models\urbanSound_classifier_v6_stronger.keras"
TEMP_FILE = "temp_record.wav"  # Geçici kayıt dosyası
SAMPLE_RATE = 22050
DURATION = 10  # saniye
N_MELS = 128
FIXED_LENGTH = 173

# ==============================
# 🎧 Mel-spektrogram çıkarma
# ==============================
def extract_mel(file_path, sr=SAMPLE_RATE, duration=DURATION, fixed_length=FIXED_LENGTH):
    y, sr = librosa.load(file_path, sr=sr, duration=duration, mono=True)
    y, _ = librosa.effects.trim(y, top_db=20)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min())
    if mel_db.shape[1] < fixed_length:
        pad = fixed_length - mel_db.shape[1]
        mel_db = np.pad(mel_db, ((0, 0), (0, pad)), mode='constant')
    else:
        mel_db = mel_db[:, :fixed_length]
    return mel_db

# ==============================
# 🧠 Model yükleme
# ==============================
print("🔄 Model yükleniyor...")
model = load_model(MODEL_PATH)
print("✅ Model başarıyla yüklendi.\n")

# ==============================
# 🎙️ Mikrofon kaydı
# ==============================
print("🎤 Şimdi konuş, ses alınıyor...")
recording = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
sd.wait()
wav.write(TEMP_FILE, SAMPLE_RATE, recording)
print("✅ Kayıt tamamlandı.\n")

# ==============================
# 🎵 Tahmin işlemi
# ==============================
mel = extract_mel(TEMP_FILE)
input_data = np.expand_dims(mel, axis=(0, -1))  # (1, 128, 173, 1)

predictions = model.predict(input_data)[0]
predicted_class = np.argmax(predictions)
confidence = predictions[predicted_class]

CLASSES = [
    "air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling",
    "engine_idling", "gun_shot", "jackhammer", "siren", "street_music"
]
predicted_label = CLASSES[predicted_class]

# ==============================
# 🧾 Sonuç
# ==============================
print("🎧 Mikrofon kaydı analizi:")
print(f"🔊 Tahmin edilen sınıf: {predicted_label}")
print(f"📈 Güven oranı: %{confidence * 100:.2f}")

# ==============================
# 📊 Görselleştirme
# ==============================
plt.figure(figsize=(10, 4))
plt.imshow(mel, aspect='auto', origin='lower')
plt.title("🎵 Mel-Spektrogram (Canlı Kayıt)")
plt.colorbar(format='%+2.0f dB')
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
plt.bar(CLASSES, predictions)
plt.xticks(rotation=45, ha='right')
plt.title("🎯 Model Tahmin Olasılıkları")
plt.ylabel("Olasılık")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
