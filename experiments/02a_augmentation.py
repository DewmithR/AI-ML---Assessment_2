"""S1 ablation: data augmentation only.

Change vs baseline: augment=True for the training loader.
Everything else stays the same (model, optimiser, epochs, seed, split).
Validation only; test set is not used.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_config, set_seed
from src.data import get_loaders
from src.evaluate import build_metrics, evaluate, save_results
from src.models import FERCNN
from src.train import fit

EXPERIMENT = "s1_augmentation"
CHANGE_MADE = "training augmentation enabled (augment=True); all other baseline settings unchanged"


def main():
    cfg = get_config(run_name=EXPERIMENT)
    set_seed(cfg["seed"])

    # Only the training split is augmented; val/test transforms stay eval-only.
    train_loader, val_loader, _test_loader = get_loaders(cfg, augment=True)

    model = FERCNN(num_classes=cfg["num_classes"])

    history = fit(model, train_loader, val_loader, cfg)

    # fit() restores the best-validation-accuracy weights before returning.
    val_metrics = evaluate(model, val_loader)

    metrics = build_metrics(
        experiment=EXPERIMENT,
        change_made=CHANGE_MADE,
        history=history,
        val_metrics=val_metrics,
        model=model,
        cfg=cfg,
    )

    out_dir = save_results(EXPERIMENT, history, metrics)

    print(f"Best epoch: {metrics['best_epoch']}")
    print(
        f"Val Acc: {metrics['val_acc']:.4f} | "
        f"P: {metrics['val_precision_macro']:.4f} | "
        f"R: {metrics['val_recall_macro']:.4f} | "
        f"F1: {metrics['val_f1_macro']:.4f}"
    )
    print(f"Results saved to: {out_dir}")


if __name__ == "__main__":
    main()
