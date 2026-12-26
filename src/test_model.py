

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import torch

from config import NUM_CLASSES, DEVICE
from src.models import build_model


model = build_model(
    name="resnet50",
    num_classes=NUM_CLASSES,
    pretrained=True
)

model = model.to(DEVICE)

# Create one sample image
dummy_input = torch.randn(1, 3, 224, 224).to(DEVICE)

# Test prediction
with torch.no_grad():
    output = model(dummy_input)

print("Output shape:", output.shape)
print("Device:", DEVICE)
