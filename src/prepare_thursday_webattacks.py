import pandas as pd
import numpy as np

# ===============================
# LOAD THURSDAY DATA
# ===============================
path = "data/raw/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv"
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
df.to_csv("data/processed/thursday_webattacks_binary.csv", index=False)
print("Saved Thursday Web Attacks (binary)")
