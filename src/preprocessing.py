import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_and_clean(csv_path):
    print("Loading dataset...")
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    # Separate labels
    labels = df["Label"]
    features = df.drop(columns=["Label"])
    features = features.select_dtypes(include=[np.number])
    features.replace([np.inf, -np.inf], np.nan, inplace=True)
    before = len(features)
    features.dropna(inplace=True)
    after = len(features)
    labels = labels.loc[features.index]
    print(f"Removed {before - after} rows with NaN/Inf")

    # Encode labels
    le = LabelEncoder()
    labels = le.fit_transform(labels)

    # Normalize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    return features_scaled, labels
