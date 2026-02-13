import numpy as np
from tensorflow.keras import layers, models, optimizers, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import os

# --- 1️⃣ Veri Yükleme ---
data_path = r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\data\X_train.npy"
X = np.load(data_path)

print("🔹 Veri boyutu:", X.shape)
print("🔹 Minimum:", np.min(X), "Maksimum:", np.max(X))

# --- 2️⃣ Normalizasyon (çok kritik) ---
X = (X - np.min(X)) / (np.max(X) - np.min(X) + 1e-8)
X = np.expand_dims(X, axis=-1).astype("float32")
print("🔹 Normalize aralık:", X.min(), "-", X.max())

input_shape = X.shape[1:]  # (yükseklik, genişlik, kanal)

# --- 3️⃣ Model Mimarisi ---
# Daha güçlü encoder-decoder yapısı
model = models.Sequential([
    # Encoder
    layers.Input(shape=input_shape),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2), padding='same'),

    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2), padding='same'),

    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2), padding='same'),

    # Decoder
    layers.Conv2DTranspose(128, (3, 3), strides=2, activation='relu', padding='same'),
    layers.BatchNormalization(),

    layers.Conv2DTranspose(64, (3, 3), strides=2, activation='relu', padding='same'),
    layers.BatchNormalization(),

    layers.Conv2DTranspose(32, (3, 3), strides=2, activation='relu', padding='same'),
    layers.BatchNormalization(),

    # Çıkış katmanı (0-1 arası sigmoid)
    layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same')
])

model.summary()

# --- 4️⃣ Model Derleme ---
optimizer = optimizers.Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='mse')

# --- 5️⃣ Eğitim Ayarları (callbacklerle) ---
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-5)

# --- 6️⃣ Model Eğitimi ---
history = model.fit(
    X, X,
    epochs=5,
    batch_size=16,
    validation_split=0.2,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# --- 7️⃣ Loss Grafiği ---
plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], label='Train Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2, linestyle='--')
plt.title("Autoencoder Loss Eğrisi")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# --- 8️⃣ Modeli Kaydet ---
save_path = r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\models\autoencoder_citysound_v2.h5"
os.makedirs(os.path.dirname(save_path), exist_ok=True)
model.save(save_path)

print(f"\n✅ Eğitim tamamlandı, model kaydedildi: {save_path}")
