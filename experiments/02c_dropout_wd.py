"""S3 ablation: regularisation (dropout + weight decay).

Owner: Udara

Change vs baseline-v1: only the regularisation settings, passed as
arguments (FERCNN(dropout=...) and get_config(weight_decay=...)).
Everything else stays as the baseline: model architecture, augment=False,
no weighted sampler, Adam lr 0.001, batch size 64, 30 epochs, seed 42,
same train/val split. fit() restores the best-validation-accuracy epoch.
Validation only; the test set is not used.

Variants (one factor at a time, then combined):
    s3_dropout      dropout=0.5 in the classifier head, weight_decay=0
    s3_weight_decay dropout=0.0, weight_decay=1e-4 (Adam L2 penalty)
    s3_dropout_wd   dropout=0.5 + weight_decay=1e-4

Usage:
    python -u experiments/02c_dropout_wd.py                 # all three
    python -u experiments/02c_dropout_wd.py --only s3_dropout
"""

import argparse
import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_config, set_seed
from src.data import get_loaders
from src.evaluate import build_metrics, evaluate, save_results
from src.models import FERCNN
from src.train import fit

# Regularisation values tested in S3
DROPOUT = 0.5
WEIGHT_DECAY = 1e-4

# S3 variants: only dropout and/or weight decay change
VARIANTS = {
    "s3_dropout": {
        "dropout": DROPOUT,
        "weight_decay": 0.0,
        "change_made": f"regularisation: dropout={DROPOUT} in classifier "
                       f"head only (weight_decay=0.0, as baseline)",
    },
    "s3_weight_decay": {
        "dropout": 0.0,
        "weight_decay": WEIGHT_DECAY,
        "change_made": f"regularisation: weight_decay={WEIGHT_DECAY} only "
                       f"(dropout=0.0, as baseline)",
    },
    "s3_dropout_wd": {
        "dropout": DROPOUT,
        "weight_decay": WEIGHT_DECAY,
        "change_made": f"regularisation: dropout={DROPOUT} + "
                       f"weight_decay={WEIGHT_DECAY}",
    },
}


def run_variant(name, epochs=None):
    spec = VARIANTS[name]
    print(f"\n=== {name}: {spec['change_made']} ===")

    # Baseline config with only weight decay (and run name) overridden
    overrides = dict(run_name=name, weight_decay=spec["weight_decay"])
    if epochs is not None:
        overrides["epochs"] = epochs
    cfg = get_config(**overrides)
    set_seed(cfg["seed"])
    train_loader, val_loader, _test_loader = get_loaders(
        cfg,
        augment=False,
        weighted_sampler=False
    )

    # Baseline architecture with dropout set by the variant
    model = FERCNN(num_classes=cfg["num_classes"], dropout=spec["dropout"])

    # Train; 
    history = fit(model, train_loader, val_loader, cfg)

    # Evaluate on the validation set only 
    val_metrics = evaluate(model, val_loader)

    metrics = build_metrics(
        experiment=name,
        change_made=spec["change_made"],
        history=history,
        val_metrics=val_metrics,
        model=model,
        cfg=cfg,
    )
    metrics["dropout"] = spec["dropout"]

    # Save metrics, history, predictions, curves and confusion matrix
    # to results/<name>/
    out_dir = save_results(name, history, metrics)

    print(f"Best epoch: {metrics['best_epoch']}")
    print(
        f"{name}: Train Acc: {metrics['train_acc']:.4f} | "
        f"Val Acc: {metrics['val_acc']:.4f} | "
        f"Gap: {metrics['train_val_gap']:.4f} | "
        f"P: {metrics['val_precision_macro']:.4f} | "
        f"R: {metrics['val_recall_macro']:.4f} | "
        f"F1: {metrics['val_f1_macro']:.4f}"
    )
    print(f"Results saved to: {out_dir}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="S3: dropout + weight decay")
    parser.add_argument(
        "--only", choices=list(VARIANTS),
        help="run just this variant (default: all three)")
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="override epochs (smoke tests only; final runs use config)")
    args = parser.parse_args()

    names = [args.only] if args.only else list(VARIANTS)
    for name in names:
        run_variant(name, epochs=args.epochs)


if __name__ == "__main__":
    main()
