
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
    # Load baseline configuration
    cfg = get_config(run_name="baseline")

    # Set seed before creating the model
    set_seed(cfg["seed"])

    # Load training, validation and test data
    train_loader, val_loader, test_loader = get_loaders(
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

    # fit() restores the first epoch with the highest validation accuracy
    best_idx = history["val_acc"].index(max(history["val_acc"]))
    print(f"Best epoch: {best_idx + 1}")
    print(f"Best-epoch Train Accuracy: {history['train_acc'][best_idx]:.4f}")
    print(f"Best-epoch Validation Accuracy: {history['val_acc'][best_idx]:.4f}")
    print(f"Final-epoch Train Accuracy: {history['train_acc'][-1]:.4f}")
    print(f"Final-epoch Validation Accuracy: {history['val_acc'][-1]:.4f}")

    # fit() restores the best-validation epoch, so evaluation uses those weights
    best_checkpoint_path = (
        Path(cfg["checkpoint_dir"])
        / f"{cfg['run_name']}_best.pth"
    )
    print(f"Best checkpoint (used for evaluation): {best_checkpoint_path}")

    # Evaluate the best-epoch model on the validation and test sets
    val_metrics = evaluate(model, val_loader)
    # Test set is evaluated for reporting only (baseline and final model)
    test_metrics = evaluate(model, test_loader)

    metrics = build_metrics(
        experiment="baseline",
        change_made="none (reference model, no augmentation)",
        history=history,
        val_metrics=val_metrics,
        model=model,
        cfg=cfg,
        test_metrics=test_metrics,
    )

    # Save metrics, history, predictions, curves and confusion matrices
    # to results/baseline/
    out_dir = save_results("baseline", history, metrics)

    # Print final validation and test metrics
    print(
        f"Val  Acc: {val_metrics['accuracy']:.4f} | "
        f"P: {val_metrics['precision']:.4f} | "
        f"R: {val_metrics['recall']:.4f} | "
        f"F1: {val_metrics['f1']:.4f}"
    )
    print(
        f"Test Acc: {test_metrics['accuracy']:.4f} | "
        f"P: {test_metrics['precision']:.4f} | "
        f"R: {test_metrics['recall']:.4f} | "
        f"F1: {test_metrics['f1']:.4f}"
    )
    print(f"Best epoch: {metrics['best_epoch']}")
    print(f"Results saved to: {out_dir}")


if __name__ == "__main__":
    main()
