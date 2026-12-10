
import torch
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"

CLASS_NAMES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

CLASSES = CLASS_NAMES
NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE = 48

# Training settings
SEED = 42
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001

# Device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def get_config(**overrides):
    config = {
        "SEED": SEED,
        "DATA_DIR": DATA_DIR,
        "IMG_SIZE": IMG_SIZE,
        "NUM_CLASSES": NUM_CLASSES,
        "CLASS_NAMES": CLASS_NAMES,
        "BATCH_SIZE": BATCH_SIZE,
        "EPOCHS": EPOCHS,
        "LEARNING_RATE": LEARNING_RATE,
        "DEVICE": DEVICE,
    }

    config.update(overrides)
    return config
