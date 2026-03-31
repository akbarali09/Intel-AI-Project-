"""
Training Pipeline for Handwritten Prescription OCR.
Trains all 3 models with early stopping, LR scheduling, and checkpointing.
"""

import os
import sys
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from data_preprocessing import get_dataloaders
from models import get_all_models, count_parameters


# ─── Configuration ──────────────────────────────────────────────────────────────

DEVICE = (
    torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cuda") if torch.cuda.is_available()
    else torch.device("cpu")
)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
METRICS_DIR = os.path.join(OUTPUT_DIR, "metrics")

TRAINING_CONFIG = {
    "CustomCNN": {
        "epochs": 50,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "patience": 10,
    },
    "HybridCNN_BiLSTM": {
        "epochs": 50,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "patience": 10,
    },
    "EfficientNet_B0": {
        "epochs": 50,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "patience": 10,
    },
}


# ─── Training Functions ─────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch, return average loss and accuracy."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def validate(model, loader, criterion, device):
    """Validate model, return average loss and accuracy."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def train_model(model, train_loader, val_loader, config, device, model_name):
    """
    Full training loop with early stopping and checkpointing.
    Returns training history dict.
    """
    print(f"\n{'='*60}")
    print(f"  TRAINING: {model_name}")
    print(f"{'='*60}")

    total_params, trainable_params = count_parameters(model)
    print(f"  Total parameters:     {total_params:>10,}")
    print(f"  Trainable parameters: {trainable_params:>10,}")
    print(f"  Device:               {device}")
    print(f"  Epochs:               {config['epochs']}")
    print(f"  Learning rate:        {config['lr']}")
    print(f"  Early stopping:       patience={config['patience']}")
    print(f"{'='*60}")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config["lr"],
        weight_decay=config["weight_decay"]
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"], eta_min=1e-6
    )

    # History tracking
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [],
        "lr": [], "epoch_time": [],
    }

    best_val_acc = 0.0
    patience_counter = 0
    best_epoch = 0

    for epoch in range(1, config["epochs"] + 1):
        epoch_start = time.time()

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # Validate
        val_loss, val_acc = validate(
            model, val_loader, criterion, device
        )

        # Step scheduler
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        epoch_time = time.time() - epoch_start

        # Record history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)
        history["epoch_time"].append(epoch_time)

        # Progress
        print(f"  Epoch {epoch:3d}/{config['epochs']} "
              f"│ Train Loss: {train_loss:.4f}  Acc: {train_acc:6.2f}% "
              f"│ Val Loss: {val_loss:.4f}  Acc: {val_acc:6.2f}% "
              f"│ LR: {current_lr:.6f} │ {epoch_time:.1f}s",
              end="")

        # Checkpointing
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            checkpoint_path = os.path.join(
                CHECKPOINT_DIR, f"{model_name}_best.pth"
            )
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
            }, checkpoint_path)
            print(" ★ best", end="")
        else:
            patience_counter += 1

        print()

        # Early stopping
        if patience_counter >= config["patience"]:
            print(f"\n  ⚡ Early stopping at epoch {epoch} "
                  f"(best val acc: {best_val_acc:.2f}% at epoch {best_epoch})")
            break

    # Summary
    total_time = sum(history["epoch_time"])
    print(f"\n  Training complete in {total_time:.1f}s")
    print(f"  Best validation accuracy: {best_val_acc:.2f}% "
          f"(epoch {best_epoch})")

    # Save history
    history["best_val_acc"] = best_val_acc
    history["best_epoch"] = best_epoch
    history["total_params"] = total_params
    history["trainable_params"] = trainable_params
    history["total_time_seconds"] = total_time

    history_path = os.path.join(METRICS_DIR, f"{model_name}_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    return history


# ─── Main Training Pipeline ─────────────────────────────────────────────────────

def main():
    """Train all models sequentially."""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)

    print(f"Device: {DEVICE}")
    print(f"Output directory: {OUTPUT_DIR}")

    # Prepare data (only once)
    (train_loader, val_loader, test_loader,
     label_to_idx, idx_to_label, num_classes) = get_dataloaders()

    # Save label mapping
    mapping_path = os.path.join(OUTPUT_DIR, "label_mapping.json")
    # Convert idx_to_label keys to strings for JSON
    with open(mapping_path, "w") as f:
        json.dump({
            "label_to_idx": label_to_idx,
            "idx_to_label": {str(k): v for k, v in idx_to_label.items()},
            "num_classes": num_classes,
        }, f, indent=2)

    # Get all models
    all_models = get_all_models(num_classes)
    all_histories = {}

    for model_name, model in all_models.items():
        config = TRAINING_CONFIG[model_name]
        history = train_model(
            model, train_loader, val_loader, config, DEVICE, model_name
        )
        all_histories[model_name] = history

    # Save combined summary
    summary = {}
    for name, hist in all_histories.items():
        summary[name] = {
            "best_val_acc": hist["best_val_acc"],
            "best_epoch": hist["best_epoch"],
            "total_params": hist["total_params"],
            "trainable_params": hist["trainable_params"],
            "total_time_seconds": hist["total_time_seconds"],
            "final_train_acc": hist["train_acc"][-1],
            "final_train_loss": hist["train_loss"][-1],
        }

    summary_path = os.path.join(METRICS_DIR, "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("  ALL TRAINING COMPLETE")
    print("=" * 60)
    for name, s in summary.items():
        print(f"  {name:25s} │ Best Val Acc: {s['best_val_acc']:6.2f}% "
              f"│ Params: {s['trainable_params']:>10,} "
              f"│ Time: {s['total_time_seconds']:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
