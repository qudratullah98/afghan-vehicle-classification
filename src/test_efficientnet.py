
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch
from config import MODEL_NAME, NUM_CLASSES, DEVICE
from src.models import build_model

model = build_model(
    name=MODEL_NAME,
    num_classes=NUM_CLASSES,
    pretrained=True
)

model = model.to(DEVICE)

dummy_input = torch.randn(2, 3, 224, 224).to(DEVICE)

with torch.no_grad():
    output = model(dummy_input)

print("Device:", DEVICE)
print("Output shape:", output.shape)
print("Model test successful!")
