import os
import numpy as np
import librosa
import sounddevice as sd
import matplotlib.pyplot as plt
from scipy.io.wavfile import write
from tensorflow.keras.models import load_model

# ==============================
# 🔧 Ayarlar
# ==============================
MODEL_PATH = r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\models\urbanSound_resnet_v4_finetuned.keras"
SAMPLE_RATE = 22050
DURATION = 6.0  # saniye
N_MELS = 128
FIXED_LENGTH = 173
TEMP_AUDIO_PATH = "temp_record.wav"

CLASSES = [
 "dog_bark",  "gun_shot"
]

# ==============================
# 🎙️ Mikrofon Kaydı
# ==============================
def record_audio(duration=DURATION, sr=SAMPLE_RATE, filename=TEMP_AUDIO_PATH):
    print(f"🎙️ {duration} saniyelik ses kaydediliyor...")
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype='float32')
    sd.wait()
    write(filename, sr, audio)
    print("✅ Ses kaydedildi:", filename)
    return filename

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
# 🎵 Mikrofondan ses al ve tahmin yap
# ==============================
audio_path = record_audio()  # 6 saniyelik kayıt alır
mel = extract_mel(audio_path)
input_data = np.expand_dims(mel, axis=(0, -1))  # (1, 128, 173, 1)

predictions = model.predict(input_data)[0]
predicted_class = np.argmax(predictions)
confidence = predictions[predicted_class]
predicted_label = CLASSES[predicted_class]

# ==============================
# 🧾 Sonuç yazdırma
# ==============================
print("\n🎧 Mikrofon Kaydı Analizi Tamamlandı")
print(f"🔊 Tahmin edilen sınıf: {predicted_label}")
print(f"📈 Güven oranı: %{confidence * 100:.2f}\n")

# ==============================
# 🎨 Görselleştirme
# ==============================
plt.figure(figsize=(10, 4))
plt.imshow(mel, aspect='auto', origin='lower')
plt.title(f"Mel-Spektrogram (Canlı Kayıt)")
plt.colorbar(format='%+2.0f dB')
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
plt.bar(CLASSES, predictions, color='royalblue')
plt.xticks(rotation=45, ha='right')
plt.title(f"🎯 Tahmin Olasılıkları ({predicted_label} → %{confidence * 100:.1f})")
plt.ylabel("Olasılık")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()