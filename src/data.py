"""FER2013 data pipeline: class counts, transforms, stratified split, loaders."""

import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms

from src.config import CLASS_NAMES, IMG_SIZE, TRAIN_DIR, TEST_DIR

# Single channel, so one mean/std of 0.5 maps pixels to [-1, 1]
MEAN, STD = (0.5,), (0.5,)
IMG_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def get_class_counts(split="train"):
    """Return {class_name: image_count} for 'train' or 'test'."""
    root = TRAIN_DIR if split == "train" else TEST_DIR
    counts = {}
    for name in CLASS_NAMES:
        folder = Path(root) / name
        counts[name] = sum(1 for f in folder.iterdir()
                           if f.suffix.lower() in IMG_EXTENSIONS)
    return counts


def get_eval_transform():
    """Used for validation, test and webcam faces. Must stay the same everywhere."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def get_train_transform(augment=False):
    """Baseline matches the eval transform; augment=True adds the S1 augmentations."""
    if not augment:
        return get_eval_transform()
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def _stratified_split(targets, val_split, seed):
    """Per class split; same seed and files give the same split on every machine"""
    rng = np.random.RandomState(seed)
    targets = np.asarray(targets)
    train_idx, val_idx = [], []
    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_split))
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    return sorted(train_idx), sorted(val_idx)


def get_loaders(cfg, augment=False, weighted_sampler=False):
    """Return train_loader, val_loader, test_loader.

    augment: applied to the train split only, never to val/test.
    weighted_sampler: oversamples rare classes (used by the class imbalance ablation).
    """
    # Two ImageFolders over the same files so only the transform differs;
    # this keeps validation images un-augmented.
    train_full = datasets.ImageFolder(cfg["train_dir"],
                                      transform=get_train_transform(augment))
    val_full = datasets.ImageFolder(cfg["train_dir"],
                                    transform=get_eval_transform())
    test_set = datasets.ImageFolder(cfg["test_dir"],
                                    transform=get_eval_transform())

    # ImageFolder orders classes alphabetically; labels must match config
    assert train_full.classes == list(cfg["class_names"]), (
        f"Class order mismatch: {train_full.classes}")

    train_idx, val_idx = _stratified_split(
        train_full.targets, cfg["val_split"], cfg["seed"])
    train_set = Subset(train_full, train_idx)
    val_set = Subset(val_full, val_idx)

    sampler = None
    if weighted_sampler:
        train_targets = np.array(train_full.targets)[train_idx]
        class_freq = np.bincount(train_targets, minlength=cfg["num_classes"])
        sample_weights = 1.0 / class_freq[train_targets]
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_idx), replacement=True)

    g = torch.Generator().manual_seed(cfg["seed"])
    pin = cfg["device"].type == "cuda"
    common = dict(batch_size=cfg["batch_size"],
                  num_workers=cfg["num_workers"], pin_memory=pin)

    train_loader = DataLoader(train_set, shuffle=(sampler is None),
                              sampler=sampler, generator=g, **common)
    val_loader = DataLoader(val_set, shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common)
    return train_loader, val_loader, test_loader