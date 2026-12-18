import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_config, set_seed
from src.data import get_loaders
from src.evaluate import build_metrics, evaluate, save_results
from src.models import FERCNN
from src.train import fit

# S2 variants
VARIANTS = {
    "s2_bn": {
        "model_kwargs": dict(use_bn=True),
        "change_made": "architecture: batch normalisation only "
                       "(filters=(32,64,128), dropout=0.0, as baseline)",
    },
    "s2_wider": {
        "model_kwargs": dict(use_bn=True, filters=(64, 128, 256)),
        "change_made": "architecture: batch normalisation + wider filters "
                       "(64,128,256)",
    },
    "s2_deeper": {
        "model_kwargs": dict(use_bn=True, filters=(32, 64, 128, 256)),
        "change_made": "architecture: batch normalisation + extra conv block "
                       "(32,64,128,256)",
    },
}


def run_variant(name, cfg):
    spec = VARIANTS[name]
    print(f"\n=== {name}: {spec['change_made']} ===")

    run_cfg = dict(cfg, run_name=name)
    train_loader, val_loader, _test_loader = get_loaders(
        run_cfg, augment=False, weighted_sampler=False)

    set_seed(run_cfg["seed"])
    model = FERCNN(num_classes=run_cfg["num_classes"],
                   dropout=0.0,
                   **spec["model_kwargs"])

    history = fit(model, train_loader, val_loader, run_cfg)
    val_metrics = evaluate(model, val_loader)

    metrics = build_metrics(
        experiment=name,
        change_made=spec["change_made"],
        history=history,
        val_metrics=val_metrics,
        model=model,
        cfg=run_cfg,
    )
    save_results(name, history, metrics)

    print(f"{name}: best_epoch={metrics['best_epoch']} "
          f"val_acc={metrics['val_acc']:.4f} "
          f"val_precision_macro={metrics['val_precision_macro']:.4f} "
          f"val_recall_macro={metrics['val_recall_macro']:.4f} "
          f"params={metrics['params']}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", choices=sorted(VARIANTS),
        help="run just this variant (default: all three)")
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="override epochs (smoke tests only; default uses config)")
    args = parser.parse_args()

    cfg = get_config()
    if args.epochs is not None:
        cfg = dict(cfg, epochs=args.epochs)

    names = [args.only] if args.only else list(VARIANTS)
    for name in names:
        run_variant(name, cfg)


if __name__ == "__main__":
    main()
