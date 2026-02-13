import os
import librosa
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt

# ==============================
# 🔧 Ayarlar
# ==============================
DATASET_CSV = r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\data\archive\UrbanSound8K.csv"
AUDIO_BASE_PATH = r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\data"
MODEL_SAVE_PATH = r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\models\urbanSound_resnet_v4_finetuned.keras"

SAMPLE_RATE = 22050
DURATION = 6.0
N_MELS = 128
FIXED_LENGTH = 173
MAX_FILES_PER_CLASS = 400
EPOCHS = 60
BATCH_SIZE = 16

# ==============================
# 🎧 Mel-spektrogram çıkarma (augment)
# ==============================
def augment_audio(y, sr):
    if np.random.rand() < 0.5:
        y = librosa.effects.pitch_shift(y, sr, n_steps=np.random.uniform(-3, 3))
    if np.random.rand() < 0.5:
        y = librosa.effects.time_stretch(y, np.random.uniform(0.8, 1.2))
    if np.random.rand() < 0.3:
        y = y + 0.005 * np.random.randn(len(y))
    return y

def extract_mel(file_path, sr=SAMPLE_RATE, duration=DURATION, fixed_length=FIXED_LENGTH):
    try:
        y, sr = librosa.load(file_path, sr=sr, duration=duration, mono=True)
        y, _ = librosa.effects.trim(y, top_db=20)
        if np.random.rand() < 0.5:
            y = augment_audio(y, sr)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min())
        if mel_db.shape[1] < fixed_length:
            mel_db = np.pad(mel_db, ((0, 0), (0, fixed_length - mel_db.shape[1])), mode='constant')
        else:
            mel_db = mel_db[:, :fixed_length]
        return mel_db
    except:
        return None

# ==============================
# 📊 Veri yükleme
# ==============================
def load_data(metadata_csv, base_path, max_per_class=MAX_FILES_PER_CLASS):
    df = pd.read_csv(metadata_csv)
    df["file_path"] = df.apply(lambda row: f"archive/fold{row['fold']}/{row['slice_file_name']}", axis=1)
    classes = sorted(df["class"].unique())
    print(f"Sınıflar ({len(classes)}): {classes}")

    X, y = [], []
    for label in classes:
        subset = df[df["class"] == label].head(max_per_class)
        for rel_path in subset["file_path"]:
            full_path = os.path.join(base_path, rel_path)
            if not os.path.exists(full_path):
                continue
            mel = extract_mel(full_path)
            if mel is not None:
                X.append(mel)
                y.append(label)
    return np.array(X), np.array(y), classes

print("🎧 UrbanSound8K verileri yükleniyor...")
X, y, classes = load_data(DATASET_CSV, AUDIO_BASE_PATH)
X = np.expand_dims(X, -1)

le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_cat = tf.keras.utils.to_categorical(y_encoded)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.2, stratify=y_encoded, random_state=42
)
print(f"✅ {X_train.shape[0]} train | {X_test.shape[0]} test")

# ==============================
# ⚖️ Class Weights
# ==============================
cw = compute_class_weight('balanced', classes=np.unique(y_encoded), y=y_encoded)
class_weights = dict(enumerate(cw))

# ==============================
# 🧠 Model (ResNet50 Fine-tuning)
# ==============================
inputs = layers.Input(shape=(X_train.shape[1], X_train.shape[2], 1))
x = layers.Concatenate(axis=-1)([inputs, inputs, inputs])  # 3-kanal dönüşüm

base_model = ResNet50(
    include_top=False,
    weights='imagenet',
    input_shape=(X_train.shape[1], X_train.shape[2], 3),
    pooling='avg'
)

# 🔓 Daha fazla katmanı aç (son 60 katman serbest)
for layer in base_model.layers[:-60]:
    layer.trainable = False
for layer in base_model.layers[-60:]:
    layer.trainable = True

x = base_model(x, training=True)
x = layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(len(classes), activation='softmax')(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=Adam(learning_rate=5e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==============================
# 📉 Callback’ler
# ==============================
callbacks = [
    ReduceLROnPlateau(monitor='val_loss', factor=0.6, patience=5, min_lr=1e-6, verbose=1),
    EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True, verbose=1),
    ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)
]

# ==============================
# 🚀 Eğitim
# ==============================
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# ==============================
# 💾 Model kaydet
# ==============================
model.save(MODEL_SAVE_PATH)
print("✅ Fine-tuned model kaydedildi:", MODEL_SAVE_PATH)

# ==============================
# 📈 Grafik
# ==============================
plt.figure(figsize=(8, 4))
plt.plot(history.history['accuracy'], label='Eğitim')
plt.plot(history.history['val_accuracy'], label='Doğrulama')
plt.legend(); plt.title('Fine-tuned Doğruluk'); plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.grid()
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(history.history['loss'], label='Eğitim')
plt.plot(history.history['val_loss'], label='Doğrulama')
plt.legend(); plt.title('Fine-tuned Loss'); plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.grid()
plt.show()
