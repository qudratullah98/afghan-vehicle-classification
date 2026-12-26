from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Available trained models
MODEL_CONFIG = {
    "resnet50": {
        "name": "ResNet50",
        "checkpoint": BASE_DIR / "outputs" / "resnet50" / "resnet50_best.pth",
        "mapping": BASE_DIR / "outputs" / "resnet50" / "class_mapping.json",
    },

    "efficientnet_b0": {
        "name": "EfficientNet-B0",
        "checkpoint": BASE_DIR / "outputs" / "efficientnet_b0" / "efficientnet_b0_best.pth",
        "mapping": BASE_DIR / "outputs" / "efficientnet_b0" / "class_mapping.json",
    },

    "mobilenet_v3_large": {
        "name": "MobileNetV3-Large",
        "checkpoint": BASE_DIR / "outputs" / "mobilenet_v3_large" / "mobilenet_v3_large_best.pth",
        "mapping": BASE_DIR / "outputs" / "mobilenet_v3_large" / "class_mapping.json",
    },
}