
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.data_loader import create_data_loaders


train_loader, validation_loader, class_to_idx = create_data_loaders()

# Get one batch
images, labels = next(iter(train_loader))

print("\nTraining batch shape:", images.shape)
print("Labels shape:", labels.shape)

print("Number of classes:", len(class_to_idx))
print("Training batches:", len(train_loader))
print("Validation batches:", len(validation_loader))
