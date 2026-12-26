
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch

from config import DEVICE, NUM_CLASSES
from src.models import build_model


def main():

    print("Testing MobileNetV3-Large...")

    # Build model
    model = build_model(
        name="mobilenet_v3_large",
        num_classes=NUM_CLASSES,
        pretrained=True
    ).to(DEVICE)

    model.eval()

    # Create two sample images
    dummy_images = torch.randn(
        2, 3, 224, 224
    ).to(DEVICE)

    # Test prediction
    with torch.no_grad():

        outputs = model(dummy_images)

    print("Device:", DEVICE)
    print("Input shape:", dummy_images.shape)
    print("Output shape:", outputs.shape)

    print("\nMobileNetV3 test successful!")


if __name__ == "__main__":
    main()
