
import pandas as pd
from pathlib import Path
from urllib.parse import unquote
import re

BASE = Path(r"F:\Vehicle Classification\uploads")

# Input files
small = pd.read_csv(BASE / "small_vehicles.csv")
company = pd.read_csv(BASE / "company_vehicles.csv")
types = pd.read_csv(BASE / "vehicle_types.csv")

# Add source information
small["source_table"] = "small_vehicles"
company["source_table"] = "company_vehicles"

# Combine both vehicle tables
vehicles = pd.concat([small, company], ignore_index=True)

# Join vehicle types
types = types.rename(columns={
    "id": "vehicle_type_id",
    "vehicle_name": "label"
})

df = vehicles.merge(
    types[["vehicle_type_id", "label", "capacity"]],
    on="vehicle_type_id",
    how="left"
)

# Index all existing image files
extensions = {".jpg", ".jpeg", ".png", ".webp", ".jfif", ".bmp"}

print("Scanning image folders...")

file_index = {}

for path in BASE.rglob("*"):
    if path.is_file() and path.suffix.lower() in extensions:
        file_index.setdefault(path.name.lower(), []).append(path)

print("Image files found:", sum(map(len, file_index.values())))

def find_image(row):
    for column in ["image", "file"]:
        if column not in row.index:
            continue

        value = row[column]

        if pd.isna(value) or not str(value).strip():
            continue

        value = unquote(str(value).strip())
        value = value.replace("\\", "/")

        # Remove URL query parameters
        value = value.split("?")[0]

        # Try the complete relative path
        relative = BASE / value.lstrip("/")

        if relative.is_file():
            return str(relative), "Available"

        # Try filename only, but accept only unique matches
        filename = Path(value).name.lower()
        matches = file_index.get(filename, [])

        if len(matches) == 1:
            return str(matches[0]), "Available"

        if len(matches) > 1:
            return "", "Ambiguous"

    return "", "Missing"

print("Checking database image paths...")

results = df.apply(find_image, axis=1)

df["image_path"] = [x[0] for x in results]
df["image_status"] = [x[1] for x in results]

# Keep only records with confirmed existing images
available = df[df["image_status"] == "Available"].copy()

# Save common dataset
OUTPUT = BASE / "common_vehicle_image_dataset.csv"

available.to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8-sig"
)

# Summary
print("\n========== DATASET SUMMARY ==========")
print("Small vehicle records:", len(small))
print("Company vehicle records:", len(company))
print("Combined records:", len(df))
print("Available image records:", len(available))
print("Missing images:", (df["image_status"] == "Missing").sum())
print("Ambiguous images:", (df["image_status"] == "Ambiguous").sum())

print("\n========== AVAILABLE IMAGES BY TYPE ==========")
print(
    available.groupby("label")
    .size()
    .sort_values(ascending=False)
    .to_string()
)

print("\n========== BY SOURCE ==========")
print(available["source_table"].value_counts().to_string())

print("\nSaved:", OUTPUT)
