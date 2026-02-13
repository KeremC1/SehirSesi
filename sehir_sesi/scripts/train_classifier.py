import os
import librosa
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models, optimizers
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

# ==============================
# 🔧 Ayarlar
# ==============================
DATASET_CSV = r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\data\combined_metadata.csv"
AUDIO_BASE_PATH = r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\data"
MODEL_SAVE_PATH = r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\models\citysound_classifier_v3_fixed.keras"

SAMPLE_RATE = 22050
DURATION = 6.0
N_MELS = 128
MAX_FILES_PER_CLASS = 120
FIXED_LENGTH = 431

# ==============================
# 🎵 Yardımcı Fonksiyonlar
# ==============================
def augment_audio(y, sr):
    """Veri çeşitliliğini artırmak için ses üzerinde küçük rastgele değişiklikler uygular"""
    if np.random.rand() < 0.4:
        y = librosa.effects.pitch_shift(y, sr, n_steps=np.random.uniform(-2, 2))
    if np.random.rand() < 0.4:
        y = y + np.random.normal(0, 0.003, len(y))
    if np.random.rand() < 0.3:
        y = librosa.effects.time_stretch(y, np.random.uniform(0.9, 1.1))
    return y


def extract_mel(file_path, sr=SAMPLE_RATE, duration=DURATION, fixed_length=FIXED_LENGTH, augment=False):
    """Ses dosyasından sabit uzunlukta mel-spektrogram çıkarır"""
    try:
        y, sr = librosa.load(file_path, sr=sr, duration=duration, mono=True)
        y, _ = librosa.effects.trim(y, top_db=20)
        if augment:
            y = augment_audio(y, sr)

        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min())

        # Sabit uzunluk sağla (pad veya crop)
        if mel_db.shape[1] < fixed_length:
            pad_width = fixed_length - mel_db.shape[1]
            mel_db = np.pad(mel_db, ((0, 0), (0, pad_width)), mode='constant')
        else:
            mel_db = mel_db[:, :fixed_length]

        return mel_db
    except Exception as e:
        print(f"Hata: {file_path} -> {e}")
        return None


def load_data(metadata_csv, base_path, augment=False):
    """CSV içeriğine göre tüm sesleri yükler ve mel-spektrograma çevirir"""
    df = pd.read_csv(metadata_csv)
    X, y = [], []
    classes = sorted(df["class"].unique())
    print(f"Sınıflar ({len(classes)}): {classes}")

    for label in classes:
        class_files = df[df["class"] == label]["file_path"].values[:MAX_FILES_PER_CLASS]
        for rel_path in class_files:
            full_path = os.path.join(base_path, rel_path)
            mel = extract_mel(full_path, augment=augment)
            if mel is not None:
                X.append(mel)
                y.append(label)

    X = np.array(X)
    y = np.array(y)

    # Az örnekli sınıfları çıkar
    unique, counts = np.unique(y, return_counts=True)
    valid_labels = [u for u, c in zip(unique, counts) if c > 1]
    mask = np.isin(y, valid_labels)
    X = X[mask]
    y = y[mask]

    print(f"✅ Toplam örnek sayısı (filtrelenmiş): {len(X)}")
    print(f"✅ Geçerli sınıflar: {sorted(set(y))}")
    return X, y, sorted(set(y))

# ==============================
# 📊 Veriyi yükle
# ==============================
print("🎧 Veriler yükleniyor ve spektrogramlar oluşturuluyor...")
X, y, classes = load_data(DATASET_CSV, AUDIO_BASE_PATH, augment=True)

# Kanal boyutu ekle
X = np.expand_dims(X, axis=-1)

# Etiketleri encode et
le = LabelEncoder()
y_encoded = le.fit_transform(y)
num_classes = len(le.classes_)
y_cat = to_categorical(y_encoded, num_classes=num_classes)

# Eğitim / test böl
# stratify kaldırıldı (az örnekli sınıflar nedeniyle)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.25, random_state=42
)

print(f"✅ X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"✅ X_test: {X_test.shape}, y_test: {y_test.shape}")
print(f"✅ Sınıf sayısı (model çıkışı): {num_classes}")

# ==============================
# 🧠 Model Tanımı (Gelişmiş CNN)
# ==============================
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(X.shape[1], X.shape[2], 1)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),

    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.4),

    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.GlobalAveragePooling2D(),

    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=optimizers.Adam(learning_rate=0.0008),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==============================
# 🚀 Eğitimi başlat
# ==============================
EPOCHS = 15
BATCH_SIZE = 16

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=3, restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
    verbose=1
)

# ==============================
# 💾 Modeli kaydet (.keras formatında)
# ==============================
os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
model.save(MODEL_SAVE_PATH)
print(f"✅ Model kaydedildi: {MODEL_SAVE_PATH}")

# ==============================
# 📈 Eğitim Grafiği
# ==============================
plt.figure(figsize=(8, 4))
plt.plot(history.history["accuracy"], label="Eğitim Doğruluğu", linewidth=2)
plt.plot(history.history["val_accuracy"], label="Doğrulama Doğruluğu", linewidth=2)
plt.title("📊 Model Doğruluk Grafiği")
plt.xlabel("Epoch")
plt.ylabel("Doğruluk")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
