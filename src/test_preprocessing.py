from preprocessing import load_and_clean
import pandas as pd

path = "data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

X, y = load_and_clean(path)

print("Features shape:", X.shape)
print("Labels shape:", y.shape)
print(pd.Series(y).value_counts())
