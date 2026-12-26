
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config import TRAIN_CSV, OUTPUT_DIR

# Read original training data
df = pd.read_csv(TRAIN_CSV)

# Read corrupted image report
bad_df = pd.read_csv(OUTPUT_DIR / "bad_images.csv")

# Get corrupted image paths
bad_paths = set(bad_df["image_path"].dropna())

# Exclude corrupted images
clean_df = df[~df["image_path"].isin(bad_paths)].copy()

# Save a separate clean CSV
clean_file = TRAIN_CSV.parent / "train_clean.csv"

clean_df.to_csv(clean_file, index=False)

print("Original training images:", len(df))
print("Excluded image paths:", len(bad_paths))
print("Clean training images:", len(clean_df))
print("Saved:", clean_file)
