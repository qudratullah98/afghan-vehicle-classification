import sys
from pathlib import Path

# Add project root directory to Python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config import TRAIN_CSV
from src.dataset import VehicleDataset, get_transforms


# Read labels
df = pd.read_csv(TRAIN_CSV)

classes = sorted(df["label"].unique())

class_to_idx = {
    name: index
    for index, name in enumerate(classes)
}

# Create dataset
dataset = VehicleDataset(
    csv_file=TRAIN_CSV,
    class_to_idx=class_to_idx,
    transform=get_transforms()
)

# Get first image
image, label = dataset[0]

print("\nImage shape:", image.shape)
print("Numeric label:", label)
print("Vehicle class:", classes[label])
print("Dataset length:", len(dataset))
