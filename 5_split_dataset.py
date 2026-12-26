
import pandas as pd
from sklearn.model_selection import train_test_split

INPUT = r"uploads\research_ready_vehicle_dataset.csv"
OUTPUT = r"uploads"

df = pd.read_csv(INPUT, low_memory=False)

# Remove the two known unreadable images from experiment records
bad_names = ["1740634699.png", "1740635742.png"]
df = df[~df["image_path"].str.endswith(tuple(bad_names))].copy()

# First split: 70% training, 30% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],
    random_state=42
)

# Second split: 15% validation, 15% testing
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["label"],
    random_state=42
)

train_df.to_csv(f"{OUTPUT}/train.csv", index=False)
val_df.to_csv(f"{OUTPUT}/validation.csv", index=False)
test_df.to_csv(f"{OUTPUT}/test.csv", index=False)

print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))
print("Total:", len(train_df) + len(val_df) + len(test_df))

print("\nTraining class distribution:")
print(train_df["label"].value_counts().to_string())
