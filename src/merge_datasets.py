import os
import sys
import pandas as pd

fri_path = "data/processed/ids_binary.csv"
thu_path = "data/processed/thursday_webattacks_binary.csv"

missing = [p for p in (fri_path, thu_path) if not os.path.exists(p)]
if missing:
	print("Error: missing preprocessed file(s):")
	for m in missing:
		print(f" - {m}")
	print("\nGenerate them first:")
	print("  python src/prepare_friday_ddos.py")
	print("  python src/prepare_thursday_webattacks.py")
	sys.exit(1)

df_fri = pd.read_csv(fri_path)
df_thu = pd.read_csv(thu_path)

df = pd.concat([df_fri, df_thu], axis=0)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

out_path = "data/processed/ids_fri_thu_binary.csv"
df.to_csv(out_path, index=False)

print("Merged Friday DDoS + Thursday Web Attacks")
print(df["Label"].value_counts())
print(f"Saved merged dataset to {out_path}")
