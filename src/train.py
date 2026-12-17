
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

from src.config import set_seed


def fit(model, train_loader, val_loader, cfg, class_weights=None):
    """
    Train and validate the CNN model.
    Saves the last epoch checkpoint (<run_name>_last.pth) and the best
    validation accuracy checkpoint (<run_name>_best.pth), then restores
    the best-validation weights before returning.
    """

    set_seed(cfg["seed"])

    device = cfg["device"]
    epochs = cfg["epochs"]
    learning_rate = cfg["learning_rate"]
    weight_decay = cfg["weight_decay"]
    optimizer_name = cfg["optimizer_name"]
    run_name = cfg["run_name"]

    model = model.to(device)

    if class_weights is not None:
        class_weights = class_weights.to(device)

    # Training loss
    criterion = nn.CrossEntropyLoss(weight=class_weights)


    val_criterion = nn.CrossEntropyLoss()

    # Optimizer
    if optimizer_name.lower() == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    checkpoint_dir = Path(cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / f"{run_name}_last.pth"

    # Best validation accuracy checkpoint (used for evaluation)
    best_checkpoint_path = checkpoint_dir / f"{run_name}_best.pth"
    best_val_acc = -1.0

    for epoch in range(epochs):

        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            train_correct += (predictions == labels).sum().item()
            train_total += labels.size(0)

        train_loss /= train_total
        train_acc = train_correct / train_total

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = val_criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)

                predictions = outputs.argmax(dim=1)
                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_acc:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_acc:.4f}"
        )

        # Save current epoch checkpoint (overwrites previous epoch)
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_accuracy": val_acc,
                "model_config": getattr(model, "config", None)
            },
            checkpoint_path
        )

        print("Current epoch checkpoint saved!")

        # Save best checkpoint when validation accuracy improves
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": val_acc,
                    "model_config": getattr(model, "config", None)
                },
                best_checkpoint_path
            )
            print(f"Best checkpoint saved! (Val Acc: {val_acc:.4f})")


    # Restore the best validation accuracy weights
    best_checkpoint = torch.load(
        best_checkpoint_path,
        map_location=device
    )

    model.load_state_dict(best_checkpoint["model_state_dict"])

    print(f"\nBest Epoch Restored: {best_checkpoint['epoch']} "
          f"(Val Acc: {best_checkpoint['val_accuracy']:.4f})")
    print(f"Checkpoint loaded: {best_checkpoint_path}")

    return history
