
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_DIR))

import matplotlib.pyplot as plt
from models import build_model
from config import NUM_CLASSES, OUTPUT_DIR

MODEL_NAMES = [
    "resnet50",
    "efficientnet_b0",
    "mobilenet_v3_large"
]

parameters = []
model_sizes = []

for name in MODEL_NAMES:

    model = build_model(
        name=name,
        num_classes=NUM_CLASSES,
        pretrained=False
    )

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    checkpoint_path = (
        OUTPUT_DIR / name / f"{name}_best.pth"
    )

    size_mb = checkpoint_path.stat().st_size / (1024 ** 2)

    parameters.append(total_parameters / 1_000_000)
    model_sizes.append(size_mb)

    print(
        f"{name}: {total_parameters:,} parameters, "
        f"{size_mb:.2f} MB"
    )

# Create graph folder
GRAPH_DIR = OUTPUT_DIR / "graphs"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

labels = [
    "ResNet50",
    "EfficientNet-B0",
    "MobileNetV3-Large"
]

# ==================================
# Graph 1: Model Parameters
# ==================================

plt.figure(figsize=(10, 6))

bars = plt.bar(labels, parameters)

plt.title("Model Parameter Comparison", fontsize=15)
plt.xlabel("Deep Learning Models")
plt.ylabel("Parameters (Millions)")
plt.grid(axis="y", linestyle="--", alpha=0.4)

for bar, value in zip(bars, parameters):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.2f}M",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig(
    GRAPH_DIR / "model_parameters.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# ==================================
# Graph 2: Checkpoint Size
# ==================================

plt.figure(figsize=(10, 6))

bars = plt.bar(labels, model_sizes)

plt.title("Model Checkpoint Size Comparison", fontsize=15)
plt.xlabel("Deep Learning Models")
plt.ylabel("Model Size (MB)")
plt.grid(axis="y", linestyle="--", alpha=0.4)

for bar, value in zip(bars, model_sizes):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.2f} MB",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig(
    GRAPH_DIR / "model_checkpoint_size.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

print("\nGraphs saved successfully!")
print(f"Graph folder: {GRAPH_DIR}")
