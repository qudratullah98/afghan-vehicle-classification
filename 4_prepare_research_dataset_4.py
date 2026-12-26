
import pandas as pd

BASE = r"F:\Vehicle Classification\uploads"

INPUT = BASE + r"\final_vehicle_dataset.csv"
OUTPUT = BASE + r"\research_vehicle_dataset.csv"

# Load final unique-image dataset
df = pd.read_csv(INPUT, low_memory=False)

# Select classes with at least 200 images
counts = df["label"].value_counts()
selected_classes = counts[counts >= 200].index.tolist()

# Filter dataset
research_df = df[df["label"].isin(selected_classes)].copy()

# Save research dataset
research_df.to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8-sig"
)

print("========== RESEARCH DATASET ==========")
print("Selected classes:", len(selected_classes))
print("Total images:", len(research_df))

print("\nSelected vehicle classes:")
print(research_df["label"].value_counts().to_string())

print("\nExcluded classes:")
print(counts[counts < 200].to_string())

print("\nSaved:", OUTPUT)
