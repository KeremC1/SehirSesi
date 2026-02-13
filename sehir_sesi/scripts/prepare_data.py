import pandas as pd
import os

# CSV dosyasını oku
csv_path = r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\data\archive\UrbanSound8K.csv"
df = pd.read_csv(csv_path, header=None)

# Kolon isimlerini ekleyelim (UrbanSound8K yapısına göre)
df.columns = ['slice_file_name', 'fsID', 'start', 'end', 'salience', 'fold', 'classID', 'class']

# "Normal" olarak kabul edeceğimiz sınıflar
normal_classes = ['children_playing', 'street_music', 'engine_idling']

# Normal sesleri filtrele
normal_df = df[df['class'].isin(normal_classes)]

# Tüm dosyaların yolunu oluştur
base_path = r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\data\archive"
normal_paths = []

for _, row in normal_df.iterrows():
    fold = f"fold{row['fold']}"
    filename = row['slice_file_name']
    full_path = os.path.join(base_path, fold, filename)
    if os.path.exists(full_path):
        normal_paths.append(full_path)

# Dosya yollarını kaydet
output_file = r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\data\normal_files.txt"
with open(output_file, "w") as f:
    for path in normal_paths:
        f.write(path + "\n")

print(f"✅ Toplam {len(normal_paths)} normal ses bulundu ve kaydedildi.")
