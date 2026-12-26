
import sys
import json
from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

# Find the existing model implementation in src/models.py
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_DIR / "src"))

from models import build_model

from .model_config import MODEL_CONFIG

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Must match the preprocessing used during model validation
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


@lru_cache(maxsize=3)
def load_model(model_name):
    config = MODEL_CONFIG[model_name]

    model = build_model(
        name=model_name,
        num_classes=10,
        pretrained=False
    )

    checkpoint = torch.load(
        config["checkpoint"],
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.to(DEVICE)
    model.eval()

    with open(config["mapping"], "r", encoding="utf-8") as file:
        class_mapping = json.load(file)

    # Convert {class_name: index} into {index: class_name}
    index_to_class = {
        index: class_name
        for class_name, index in class_mapping.items()
    }

    return model, index_to_class


def predict_image(image, model_name):
    if model_name not in MODEL_CONFIG:
        raise ValueError("Invalid model selection")

    model, index_to_class = load_model(model_name)

    image = image.convert("RGB")
    image_tensor = IMAGE_TRANSFORM(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(
            probabilities, dim=1
        )

    predicted_index = predicted_index.item()

    return {
        "vehicle_class": index_to_class[predicted_index],
        "confidence": round(confidence.item() * 100, 2),
        "model": MODEL_CONFIG[model_name]["name"],
    }
