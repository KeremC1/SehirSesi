import os
import argparse
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# === Eğitimde kullandığımız AYARLAR ===
TARGET_SR   = 22050
DURATION    = 2.0
N_MELS      = 96
HOP_LENGTH  = 512
FMIN, FMAX  = 20, 8000
TARGET_HW   = (96, 96)  # (mel_bands, time_frames)

# === Proje yolları (gerekirse değiştir) ===
BASE = r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi"
MODEL_PATH = os.path.join(BASE, "models", "autoencoder_citysound_v2.h5")  # kendi model adın
X_TRAIN_PATH = os.path.join(BASE, "data", "X_train.npy")                   # kalibrasyon için
OUT_DIR = os.path.join(BASE, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

def make_mel(path: str):
    """ Tek bir wav dosyasından 96x96 mel-spektrogram (0-1 normalize) üret. """
    y, sr = librosa.load(path, sr=TARGET_SR, mono=True, duration=DURATION)
    if y.size == 0:
        raise ValueError(f"Boş sinyal: {path}")

    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH, fmin=FMIN, fmax=FMAX
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Zaman eksenini sabitle
    h, w = TARGET_HW
    mel_db = librosa.util.fix_length(mel_db, size=w, axis=1)
    if mel_db.shape[0] != h:
        mel_db = librosa.util.fix_length(mel_db, size=h, axis=0)

    # 0-1 normalize
    mel_db = mel_db.astype(np.float32)
    mel_min, mel_max = mel_db.min(), mel_db.max()
    mel_norm = (mel_db - mel_min) / (mel_max - mel_min + 1e-8)

    return mel_norm  # (H,W) 0..1

def calibrate_threshold(model, x_train_path: str, sample_size: int = 1000, sigma: float = 3.0):
    """
    Eğitim verisinin bir alt kümesi üzerinde reconstruction error dağılımını ölçüp
    otomatik eşik belirle: mean + sigma*std (varsayılan 3σ).
    """
    X = np.load(x_train_path).astype("float32")
    # 0-1 aralığını sağlamlaştır (emin olmak için)
    X = (X - X.min()) / (X.max() - X.min() + 1e-8)

    if X.ndim == 3:
        X = np.expand_dims(X, -1)

    if sample_size and sample_size < X.shape[0]:
        idx = np.random.choice(X.shape[0], sample_size, replace=False)
        X = X[idx]

    X_pred = model.predict(X, verbose=0)
    # Örnek başına MSE
    errs = np.mean((X - X_pred) ** 2, axis=(1, 2, 3))
    thr = float(errs.mean() + sigma * errs.std())
    return thr, errs.mean(), errs.std()

def visualize(input_mel, recon_mel, err_map, title_suffix="", save_path=None):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    librosa.display.specshow(input_mel, x_axis="time", y_axis="mel", sr=TARGET_SR,
                             hop_length=HOP_LENGTH, ax=axes[0])
    axes[0].set_title("Girdi Mel-Spektrogram")
    librosa.display.specshow(recon_mel, x_axis="time", y_axis="mel", sr=TARGET_SR,
                             hop_length=HOP_LENGTH, ax=axes[1])
    axes[1].set_title("Model Çıkışı (Reconstruction)")
    im = axes[2].imshow(err_map, aspect="auto", origin="lower")
    axes[2].set_title("Hata Haritası (|in-out|)")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    fig.suptitle(f"Anomali Testi {title_suffix}")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="Şehir Kulağı - Anomali Testi")
    parser.add_argument("--wav", type=str, required=True, help="Test edilecek .wav dosyası yolu")
    parser.add_argument("--sigma", type=float, default=3.0, help="Eşik için kaç σ (default: 3.0)")
    parser.add_argument("--no_viz", action="store_true", help="Grafik çizme")
    args = parser.parse_args()

    # Modeli yükle
    model = load_model(MODEL_PATH, compile=False)
    print(f"✅ Model yüklendi: {MODEL_PATH}")

    # Eşikleri kalibre et (mean+3σ)
    thr, mu, std = calibrate_threshold(model, X_TRAIN_PATH, sample_size=1000, sigma=args.sigma)
    print(f"🔧 Threshold kalibrasyonu: mean={mu:.6f}, std={std:.6f}, threshold={thr:.6f}")

    # Girdiyi hazırla
    mel = make_mel(args.wav)                           # (H,W)
    mel_in = np.expand_dims(mel, axis=(0, -1))         # (1,H,W,1)

    # Rekonstrüksiyon
    mel_out = model.predict(mel_in, verbose=0)[0, :, :, 0]  # (H,W)

    # MSE skor (tek değer) + hata haritası
    mse = float(np.mean((mel - mel_out) ** 2))
    err_map = np.abs(mel - mel_out)

    status = "ANOMALİ" if mse > thr else "NORMAL"
    print(f"🎯 Sonuç: {status} | Reconstruction MSE={mse:.6f} | Threshold={thr:.6f}")

    # Kaydet / Görselleştir
    if not args.no_viz:
        base = os.path.splitext(os.path.basename(args.wav))[0]
        out_png = os.path.join(OUT_DIR, f"{base}_anomaly.png")
        visualize(mel, mel_out, err_map, title_suffix=f"({status})", save_path=out_png)
        print(f"🖼️ Görsel kaydedildi: {out_png}")

if __name__ == "__main__":
    main()
