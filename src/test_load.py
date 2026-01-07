import pandas as pd

path = "data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

df = pd.read_csv(path)
df.columns = df.columns.str.strip()

print("Shape:", df.shape)
print(df.head())
print(df["Label"].value_counts())
