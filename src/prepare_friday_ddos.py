import pandas as pd
import numpy as np

# ===============================
# LOAD FRIDAY DATA
# ===============================
path = "data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
df = pd.read_csv(path)

# Strip column names to remove leading/trailing spaces
df.columns = df.columns.str.strip()

# ===============================
# CLEAN
# ===============================
df.replace([np.inf, -np.inf], np.nan, inplace=True)
before = len(df)
df.dropna(inplace=True)
print(f"Removed {before - len(df)} rows with NaN/Inf")

# ===============================
# BINARY LABEL
# ===============================
df["Label"] = df["Label"].apply(
    lambda x: 0 if x == "BENIGN" else 1
)

# ===============================
# SAVE
# ===============================
df.to_csv("data/processed/ids_binary.csv", index=False)
print("Saved Friday DDoS (binary)")
print(df["Label"].value_counts())
