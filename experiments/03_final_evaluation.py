"""Final evaluation: selected model (S1 augmentation) on the test set.

Loads checkpoints/final_model.pth and checks validation accuracy matches S1 (0.6114).
Evaluates once on the test set and saves results to results/final_model/.
Test set is for reporting only; nothing is tuned after this.
"""

import json
import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.config import RESULTS_DIR, get_config, set_seed
from src.data import get_loaders
from src.evaluate import build_metrics, evaluate, save_results
from src.models import FERCNN

EXPERIMENT = "final_model"
SOURCE_EXPERIMENT = "s1_augmentation"
CHANGE_MADE = ("final model = S1 augmentation (augment=True for training), "
               "baseline-v1 settings otherwise; evaluated once on the test set")

# Expected S1 validation accuracy (Step 6), used as a sanity check
EXPECTED_VAL_ACC = 0.6114


def load_final_model(path, device):
    """Load final_model.pth (checkpoint dict or plain state_dict)."""
    checkpoint = torch.load(path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        model_config = checkpoint.get("model_config") or {}
        epoch = checkpoint.get("epoch")
    else:
        state_dict = checkpoint
        model_config = {}
        epoch = None

    if not isinstance(model_config, dict):
        model_config = {}

    # S1 uses the default baseline architecture
    model = FERCNN(**model_config).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, epoch


def main():
    # Same config, seed and split as baseline-v1 (S1 only changed augmentation)
    cfg = get_config(run_name=EXPERIMENT)
    set_seed(cfg["seed"])

    checkpoint_path = Path(cfg["checkpoint_dir"]) / "final_model.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"{checkpoint_path} not found. Put the shared final_model.pth "
            f"in the checkpoints/ folder first.")

    # Eval transforms are used for val/test regardless of augment
    _train_loader, val_loader, test_loader = get_loaders(cfg, augment=False)

    model, epoch = load_final_model(checkpoint_path, cfg["device"])
    print(f"Loaded: {checkpoint_path} (epoch: {epoch})")

    # Training history of the S1 run that produced these weights
    history_path = Path(RESULTS_DIR) / SOURCE_EXPERIMENT / "history.json"
    with open(history_path) as f:
        history = json.load(f)

    # Sanity check: validation accuracy must match S1
    val_metrics = evaluate(model, val_loader)
    print(f"Val Acc: {val_metrics['accuracy']:.4f} "
          f"(expected {EXPECTED_VAL_ACC:.4f})")
    if abs(val_metrics["accuracy"] - EXPECTED_VAL_ACC) > 0.001:
        raise RuntimeError(
            "Validation accuracy does not match S1. This is not the expected "
            "final_model.pth; test set NOT evaluated. Check the file.")

    # Final evaluation: test set, once
    test_metrics = evaluate(model, test_loader)

    metrics = build_metrics(
        experiment=EXPERIMENT,
        change_made=CHANGE_MADE,
        history=history,
        val_metrics=val_metrics,
        model=model,
        cfg=cfg,
        test_metrics=test_metrics,
    )
    metrics["source_experiment"] = SOURCE_EXPERIMENT
    metrics["checkpoint"] = "checkpoints/final_model.pth"
    metrics["checkpoint_epoch"] = epoch

    # to results/final_model/
    out_dir = save_results(EXPERIMENT, history, metrics)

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
    print("Test recall per class:")
    for name, value in test_metrics["recall_per_class"].items():
        print(f"  {name:<9} {value:.4f}")
    print(f"Results saved to: {out_dir}")


if __name__ == "__main__":
    main()
