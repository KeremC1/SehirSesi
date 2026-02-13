import pandas as pd
df = pd.read_csv(r"C:\Users\kerem\PycharmProjects\SesProjesi\sehir_sesi\data\combined_metadata.csv")
print(df['class'].value_counts())