
import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_config, set_seed
from src.data import get_loaders
from src.models import FERCNN
from src.train import fit


def main():
    # Load baseline configuration
    cfg = get_config(run_name="baseline")

    # Set seed before creating the model
    set_seed(cfg["seed"])

    # Load training and validation data
    train_loader, val_loader, _ = get_loaders(
        cfg,
        augment=False
    )

    # Create baseline CNN model
    model = FERCNN()

    # Train the baseline model
    history = fit(
        model,
        train_loader,
        val_loader,
        cfg
    )

    print("\nBaseline training completed!")

    print(
        f"Last Train Accuracy: "
        f"{history['train_acc'][-1]:.4f}"
    )

    print(
        f"Last Validation Accuracy: "
        f"{history['val_acc'][-1]:.4f}"
    )

    checkpoint_path = (
        Path(cfg["checkpoint_dir"])
        / f"{cfg['run_name']}_last.pth"
    )

    print(f"Checkpoint saved at: {checkpoint_path}")


if __name__ == "__main__":
    main()
