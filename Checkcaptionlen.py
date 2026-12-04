import pandas as pd
import pickle

csv_path = r"C:\Users\User\OneDrive\Desktop\Image based meme generator\Dataset\train.csv"
config_path = r"C:\Users\User\OneDrive\Desktop\Image based meme generator\Dataset\config.pkl"

df = pd.read_csv(csv_path)
lengths = df["caption"].astype(str).apply(len)

print("Percentile breakdown of caption length (chars):")
for p in [50, 75, 90, 95, 99, 100]:
    print(f"  {p}th percentile: {lengths.quantile(p / 100):.0f}")

print()
print("How many captions exceed various cutoffs:")
for cutoff in [100, 150, 200, 300]:
    count = (lengths > cutoff).sum()
    pct = 100 * count / len(lengths)
    print(f"  > {cutoff} chars: {count} rows ({pct:.1f}%)")

# ---- Choose a cutoff based on the percentiles printed above ----
# 150-200 is a reasonable starting point given your mean of ~93
NEW_MAX_LEN = 200

with open(config_path, "rb") as f:
    config = pickle.load(f)

print()
print("Old max_char_len:", config.get("max_char_len"))

config["max_char_len"] = NEW_MAX_LEN

with open(config_path, "wb") as f:
    pickle.dump(config, f)

print("New max_char_len:", config["max_char_len"])
print("config.pkl updated.")