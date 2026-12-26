
from pathlib import Path
import torch

# ==================================
# 1. PROJECT DIRECTORIES
# ==================================

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "uploads"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# ==================================
# 2. DATASET FILES
# ==================================

TRAIN_CSV = DATA_DIR / "train_clean.csv"
VALIDATION_CSV = DATA_DIR / "validation.csv"
TEST_CSV = DATA_DIR / "test.csv"

# ==================================
# 3. IMAGE SETTINGS
# ==================================

IMAGE_SIZE = 224
NUM_CLASSES = 10

# ==================================
# 4. TRAINING SETTINGS
# ==================================

BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.001

# ==================================
# 5. HARDWARE
# ==================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Selected device:", DEVICE)



# ==================================
# 6. MODEL TRAINING
# ==================================

# MODEL_NAME = "resnet50"
# MODEL_NAME = "efficientnet_b0"
MODEL_NAME = "mobilenet_v3_large"

LEARNING_RATE = 0.0001

WEIGHT_DECAY = 0.0001

EPOCHS = 10

RANDOM_SEED = 42

NUM_WORKERS = 0

SAVE_DIR = OUTPUT_DIR / MODEL_NAME

SAVE_DIR.mkdir(parents=True, exist_ok=True)
