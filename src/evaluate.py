"""Evaluation utilities: metrics, plots, saving and comparing experiment results.

Owner: Udara

Shared interface (see team plan, Section 4):
    evaluate(model, loader)                     -> dict of metrics
    plot_curves(history, path)                  -> saves training/validation curves
    plot_confusion_matrix(y_true, y_pred, path) -> saves confusion matrix
    save_results(name, history, metrics)        -> results/<name>/metrics.json + figures
    compare_results(results_dir)                -> comparison table (pandas DataFrame)

Extra helpers (optional, do not change the agreed signatures above):
    count_params(model)                         -> number of trainable parameters
    build_metrics(...)                          -> standard metrics.json dictionary
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.config import CLASS_NAMES, NUM_CLASSES, RESULTS_DIR

STANDARD_COLUMNS = [
    "experiment", "change_made", "train_acc", "val_acc", "train_val_gap",
    "val_precision_macro", "val_recall_macro", "params", "epochs", "seed",
]


# Metrics
def evaluate(model, loader, device=None):
    """Run the model over a loader and return metrics.

    Loss is plain (unweighted) cross-entropy, so results stay comparable even
    for the class-imbalance experiment that trains with a weighted loss.

    Returns a dict with:
        loss, accuracy, precision, recall   (precision/recall are macro averages)
        f1                                  (macro, extra)
        precision_per_class, recall_per_class, f1_per_class   ({class: value})
        y_true, y_pred                      (lists of class indices)
    """
    if device is None:
        device = next(model.parameters()).device

    criterion = nn.CrossEntropyLoss()
    model.eval()

    total_loss, total = 0.0, 0
    y_true, y_pred = [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item() * labels.size(0)
            total += labels.size(0)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(outputs.argmax(dim=1).cpu().tolist())

    labels_idx = list(range(NUM_CLASSES))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average=None, zero_division=0)

    return {
        "loss": total_loss / total,
        "accuracy": float(np.mean(np.array(y_true) == np.array(y_pred))),
        "precision": float(prec.mean()),
        "recall": float(rec.mean()),
        "f1": float(f1.mean()),
        "precision_per_class": dict(zip(CLASS_NAMES, map(float, prec))),
        "recall_per_class": dict(zip(CLASS_NAMES, map(float, rec))),
        "f1_per_class": dict(zip(CLASS_NAMES, map(float, f1))),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def count_params(model):
    """Number of trainable parameters (reported as 'params' in metrics.json)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_metrics(experiment, change_made, history, val_metrics, model, cfg,
                  test_metrics=None):
    """Build the standard metrics dictionary for save_results().

    train.fit() restores the best-validation-accuracy epoch, so train_acc is
    taken from that epoch of `history` (best_epoch = first epoch with the
    highest val_acc). val_acc, precision/recall and the confusion matrix come
    from `val_metrics` = evaluate(model, val_loader) on the restored weights.
    Pass test_metrics only for the baseline and the final model (Section 7).
    """
    # Best epoch = first epoch with the highest val_acc (same rule as fit())
    best_idx = int(np.argmax(history["val_acc"]))
    train_acc = history["train_acc"][best_idx]
    val_acc = val_metrics["accuracy"]
    metrics = {
        "experiment": experiment,
        "change_made": change_made,
        "train_acc": train_acc,
        "val_acc": val_acc,
        "train_val_gap": train_acc - val_acc,
        "val_loss": val_metrics["loss"],
        "val_precision_macro": val_metrics["precision"],
        "val_recall_macro": val_metrics["recall"],
        "val_f1_macro": val_metrics["f1"],
        "val_precision_per_class": val_metrics["precision_per_class"],
        "val_recall_per_class": val_metrics["recall_per_class"],
        "params": count_params(model),
        "epochs": cfg["epochs"],
        "best_epoch": best_idx + 1,
        "seed": cfg["seed"],
        "batch_size": cfg["batch_size"],
        "learning_rate": cfg["learning_rate"],
        "weight_decay": cfg["weight_decay"],
        "y_true": val_metrics["y_true"],
        "y_pred": val_metrics["y_pred"],
    }
    if test_metrics is not None:
        metrics.update({
            "test_acc": test_metrics["accuracy"],
            "test_loss": test_metrics["loss"],
            "test_precision_macro": test_metrics["precision"],
            "test_recall_macro": test_metrics["recall"],
            "test_f1_macro": test_metrics["f1"],
            "test_precision_per_class": test_metrics["precision_per_class"],
            "test_recall_per_class": test_metrics["recall_per_class"],
            "test_y_true": test_metrics["y_true"],
            "test_y_pred": test_metrics["y_pred"],
        })
    return metrics


# Plots
def plot_curves(history, path, title=None):
    """Save loss and accuracy curves (train vs validation) to `path`."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))

    ax_loss.plot(epochs, history["train_loss"], label="Train")
    ax_loss.plot(epochs, history["val_loss"], label="Validation")
    ax_loss.set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy loss")

    ax_acc.plot(epochs, history["train_acc"], label="Train")
    ax_acc.plot(epochs, history["val_acc"], label="Validation")
    ax_acc.set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")

    for ax in (ax_loss, ax_acc):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend()
    if title:
        fig.suptitle(title)

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, path, normalize=True, title=None):
    """Save a confusion matrix to `path`.

    normalize=True shows row percentages (recall per true class), which is
    easier to read with FER2013's imbalance (Disgust is tiny); raw counts are
    printed underneath each percentage.
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float),
                        where=row_sums != 0)
    shown = cm_norm if normalize else cm

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    names = [c.capitalize() for c in CLASS_NAMES]
    ax.set(xticks=range(NUM_CLASSES), yticks=range(NUM_CLASSES),
           xticklabels=names, yticklabels=names,
           xlabel="Predicted label", ylabel="True label",
           title=title or "Confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    threshold = shown.max() / 2 if shown.max() > 0 else 0.5
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            text = (f"{cm_norm[i, j]:.0%}\n({cm[i, j]})" if normalize
                    else str(cm[i, j]))
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="white" if shown[i, j] > threshold else "black")

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# Saving and comparing results
def _to_json_safe(obj):
    """Convert numpy/torch/Path values so json.dump does not fail."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    if isinstance(obj, (Path, torch.device)):
        return str(obj)
    return obj


def save_results(name, history, metrics, results_dir=RESULTS_DIR):
    """Write results/<name>/ with metrics.json, history.json and figures.

    metrics should come from build_metrics() (or contain at least the
    STANDARD_COLUMNS). Prediction lists are moved to predictions.json so
    metrics.json stays readable. Figures:
        curves.png                 (if history is given)
        confusion_matrix.png       (validation, if y_true/y_pred present)
        confusion_matrix_test.png  (if test_y_true/test_y_pred present)
    """
    out_dir = Path(results_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = dict(metrics)
    metrics.setdefault("experiment", name)
    missing = [c for c in STANDARD_COLUMNS if c not in metrics]
    if missing:
        print(f"[save_results] Warning: {name} is missing {missing}")

    pred_keys = ["y_true", "y_pred", "test_y_true", "test_y_pred"]
    predictions = {k: metrics.pop(k) for k in pred_keys if k in metrics}

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(_to_json_safe(metrics), f, indent=2)
    if predictions:
        with open(out_dir / "predictions.json", "w") as f:
            json.dump(_to_json_safe(predictions), f)

    if history:
        with open(out_dir / "history.json", "w") as f:
            json.dump(_to_json_safe(history), f, indent=2)
        plot_curves(history, out_dir / "curves.png",
                    title=f"{name}: training and validation curves")

    if "y_true" in predictions and "y_pred" in predictions:
        plot_confusion_matrix(predictions["y_true"], predictions["y_pred"],
                              out_dir / "confusion_matrix.png",
                              title=f"{name}: validation confusion matrix")
    if "test_y_true" in predictions and "test_y_pred" in predictions:
        plot_confusion_matrix(predictions["test_y_true"],
                              predictions["test_y_pred"],
                              out_dir / "confusion_matrix_test.png",
                              title=f"{name}: test confusion matrix")

    print(f"[save_results] Saved to {out_dir}")
    return out_dir


def compare_results(results_dir=RESULTS_DIR, save_csv=True):
    """Read every results/<name>/metrics.json and return a comparison table.

    Folders without metrics.json (e.g. results/dewmith/ exploration figures)
    are skipped. Rows are sorted by validation accuracy (model selection uses
    validation only). Also writes results/comparison.csv when save_csv=True.
    """
    rows = []
    for metrics_file in sorted(Path(results_dir).glob("*/metrics.json")):
        with open(metrics_file) as f:
            data = json.load(f)
        data.setdefault("experiment", metrics_file.parent.name)
        rows.append(data)

    if not rows:
        print(f"[compare_results] No metrics.json found in {results_dir}")
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    df = pd.DataFrame(rows)
    extra = [c for c in ("val_loss", "val_f1_macro", "test_acc") if c in df]
    columns = [c for c in STANDARD_COLUMNS if c in df] + extra
    df = (df[columns].sort_values("val_acc", ascending=False)
          .reset_index(drop=True))

    if save_csv:
        df.to_csv(Path(results_dir) / "comparison.csv", index=False)
    return df
