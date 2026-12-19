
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
from src.evaluate import evaluate, build_metrics, save_results


def main():
    # Keep the original baseline configuration
    cfg = get_config(run_name="s4_class_imbalance")

    # Use the same seed as baseline
    set_seed(cfg["seed"])

    # Enable weighted random sampler only
    train_loader, val_loader, _ = get_loaders(
        cfg,
        augment=False,
        weighted_sampler=True
    )

    # Use the default baseline CNN architecture
    model = FERCNN()

    # Train using the same baseline training settings
    history = fit(
        model,
        train_loader,
        val_loader,
        cfg
    )

    # Evaluate using validation set only
    val_metrics = evaluate(
        model,
        val_loader,
        device=cfg["device"]
    )

    # Build experiment metrics
    metrics = build_metrics(
        experiment="s4_class_imbalance",
        change_made="WeightedRandomSampler",
        history=history,
        val_metrics=val_metrics,
        model=model,
        cfg=cfg
    )

    # Save S4 results
    save_results(
        name="s4_class_imbalance",
        history=history,
        metrics=metrics,
        results_dir=PROJECT_ROOT / "results"
    )

    print("\nS4 Class Imbalance Training Completed!")

    print(
        f"Last Train Accuracy: "
        f"{history['train_acc'][-1]:.4f}"
    )

    print(
        f"Last Validation Accuracy: "
        f"{history['val_acc'][-1]:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{val_metrics['accuracy']:.4f}"
    )

    print(
        "Results saved in: "
        f"{PROJECT_ROOT / 'results' / 's4_class_imbalance'}"
    )


if __name__ == "__main__":
    main()
