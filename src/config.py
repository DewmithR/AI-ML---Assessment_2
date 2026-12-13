
import random
import numpy as np
import torch
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

# Dataset classes (Alphabetical order)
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
NUM_CLASSES = 7
IMG_SIZE = 48

# Dataset validation
VAL_SPLIT = 0.2
EXPECTED_TRAIN = 28709
EXPECTED_TEST = 7178

# Training settings
SEED = 42
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001
OPTIMIZER_NAME = "Adam"
WEIGHT_DECAY = 0.0
NUM_WORKERS = 0
RUN_NAME = "baseline"

# Device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seed(seed):
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_config(**overrides):
    """Return a fresh configuration dictionary with optional overrides."""

    config = {
        "seed": SEED,
        "project_root": PROJECT_ROOT,
        "data_dir": DATA_DIR,
        "train_dir": TRAIN_DIR,
        "test_dir": TEST_DIR,
        "checkpoint_dir": CHECKPOINT_DIR,
        "results_dir": RESULTS_DIR,
        "class_names": list(CLASS_NAMES),
        "num_classes": NUM_CLASSES,
        "img_size": IMG_SIZE,
        "val_split": VAL_SPLIT,
        "expected_train": EXPECTED_TRAIN,
        "expected_test": EXPECTED_TEST,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "optimizer_name": OPTIMIZER_NAME,
        "weight_decay": WEIGHT_DECAY,
        "num_workers": NUM_WORKERS,
        "run_name": RUN_NAME,
        "device": DEVICE,
    }

    unknown_keys = set(overrides) - set(config.keys())

    if unknown_keys:
        raise ValueError(
            f"Unknown configuration keys: {unknown_keys}"
        )

    config.update(overrides)

    return config
