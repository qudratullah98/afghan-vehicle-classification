
import pandas as pd
import hashlib

BASE = r"F:\Vehicle Classification\uploads"

INPUT = BASE + r"\common_vehicle_image_dataset.csv"
OUTPUT = BASE + r"\final_vehicle_dataset.csv"

df = pd.read_csv(INPUT)

hashes = []

print("Calculating image hashes...")

for path in df["image_path"]:
    with open(path, "rb") as f:
        hashes.append(hashlib.sha256(f.read()).hexdigest())

df["sha256"] = hashes

# Keep first occurrence and its label
final_df = df.drop_duplicates(
    subset="sha256",
    keep="first"
).copy()

final_df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

print("\n========== FINAL DATASET ==========")
print("Original records:", len(df))
print("Unique images:", len(final_df))
print("Removed duplicates:", len(df) - len(final_df))
print("Vehicle classes:", final_df["label"].nunique())

print("\nImages per class:")
print(final_df["label"].value_counts().to_string())

print("\nSaved:", OUTPUT)
