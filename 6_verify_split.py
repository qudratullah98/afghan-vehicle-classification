
import pandas as pd

base = "uploads/"

train = pd.read_csv(base + "train.csv")
val = pd.read_csv(base + "validation.csv")
test = pd.read_csv(base + "test.csv")

datasets = {
    "Training": train,
    "Validation": val,
    "Testing": test
}

print("========== DATASET SUMMARY ==========")

for name, df in datasets.items():
    print(f"\n{name}:")
    print("Images:", len(df))
    print("Classes:", df["label"].nunique())
    print(df["label"].value_counts().to_string())

# Check path overlap
train_paths = set(train["image_path"])
val_paths = set(val["image_path"])
test_paths = set(test["image_path"])

print("\n========== OVERLAP CHECK ==========")
print("Train/Validation:", len(train_paths & val_paths))
print("Train/Test:", len(train_paths & test_paths))
print("Validation/Test:", len(val_paths & test_paths))
