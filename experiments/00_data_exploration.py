"""Class distribution, sample images and split check.
Run from the repo root
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
from torchvision import datasets

from src.config import get_config, set_seed, CLASS_NAMES
from src.data import get_class_counts, get_loaders

cfg = get_config()
set_seed(cfg["seed"])
out_dir = cfg["results_dir"] / "dewmith"
out_dir.mkdir(parents=True, exist_ok=True)

train_counts = get_class_counts("train")
test_counts = get_class_counts("test")
print(f"{'class':<10}{'train':>8}{'test':>8}")
for c in CLASS_NAMES:
    print(f"{c:<10}{train_counts[c]:>8}{test_counts[c]:>8}")
print("TOTAL     ", sum(train_counts.values()), sum(test_counts.values()))

# Fails if your local dataset differs from the one the group agreed on
assert sum(train_counts.values()) == cfg["expected_train"], "train count differs"
assert sum(test_counts.values()) == cfg["expected_test"], "test count differs"

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, counts, title in zip(axes, (train_counts, test_counts),
                             ("Training set", "Test set")):
    bars = ax.bar(CLASS_NAMES, counts.values(), color="steelblue")
    ax.bar_label(bars)
    ax.set_title(f"FER2013 class distribution: {title}")
    ax.set_xlabel("Expression class")
    ax.tick_params(axis="x", rotation=45)
axes[0].set_ylabel("Number of images")
plt.tight_layout()
plt.savefig(out_dir / "class_distribution.png", dpi=150)
plt.close()

ds = datasets.ImageFolder(cfg["train_dir"])
fig, axes = plt.subplots(1, 7, figsize=(14, 2.5))
for i, name in enumerate(CLASS_NAMES):
    idx = ds.targets.index(i)
    axes[i].imshow(ds[idx][0].convert("L"), cmap="gray")
    axes[i].set_title(name)
    axes[i].axis("off")
plt.tight_layout()
plt.savefig(out_dir / "sample_images.png", dpi=150)
plt.close()

# Sanity check of the split and one batch from the loader
train_loader, val_loader, test_loader = get_loaders(cfg)
print("train/val/test sizes:", len(train_loader.dataset),
      len(val_loader.dataset), len(test_loader.dataset))
x, y = next(iter(train_loader))
print("batch shape:", tuple(x.shape), "| min/max:",
      round(x.min().item(), 2), round(x.max().item(), 2))
assert x.shape[1:] == (1, 48, 48)
print("Saved figures to", out_dir)