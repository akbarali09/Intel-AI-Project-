"""
Evaluation & Metrics for Handwritten Prescription OCR.
Generates comprehensive metrics, confusion matrices, training curves,
and sample predictions for all trained models.
"""

import os
import sys
import json
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, top_k_accuracy_score,
)
from collections import defaultdict

from data_preprocessing import get_dataloaders, IMG_HEIGHT, IMG_WIDTH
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
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

# Styling
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#c9d1d9",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "text.color": "#c9d1d9",
    "grid.color": "#21262d",
    "font.family": "sans-serif",
    "font.size": 11,
})

COLORS = {
    "CustomCNN": "#58a6ff",
    "HybridCNN_BiLSTM": "#f97583",
    "EfficientNet_B0": "#56d364",
}


# ─── Evaluation Functions ───────────────────────────────────────────────────────

def evaluate_model(model, test_loader, device):
    """Run model on test set, return all predictions and probabilities."""
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)

            all_labels.extend(labels.numpy())
            all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.vstack(all_probs)

    return all_labels, all_preds, all_probs


def compute_metrics(y_true, y_pred, y_probs, num_classes):
    """Compute comprehensive metrics."""
    metrics = {}
    metrics["accuracy"] = accuracy_score(y_true, y_pred) * 100
    metrics["precision_macro"] = precision_score(
        y_true, y_pred, average="macro", zero_division=0) * 100
    metrics["recall_macro"] = recall_score(
        y_true, y_pred, average="macro", zero_division=0) * 100
    metrics["f1_macro"] = f1_score(
        y_true, y_pred, average="macro", zero_division=0) * 100
    metrics["precision_weighted"] = precision_score(
        y_true, y_pred, average="weighted", zero_division=0) * 100
    metrics["recall_weighted"] = recall_score(
        y_true, y_pred, average="weighted", zero_division=0) * 100
    metrics["f1_weighted"] = f1_score(
        y_true, y_pred, average="weighted", zero_division=0) * 100

    # Top-5 accuracy
    try:
        k = min(5, num_classes)
        metrics["top5_accuracy"] = top_k_accuracy_score(
            y_true, y_probs, k=k, labels=list(range(num_classes))
        ) * 100
    except Exception:
        metrics["top5_accuracy"] = -1

    return metrics


# ─── Plotting Functions ─────────────────────────────────────────────────────────

def plot_training_curves(all_histories, save_dir):
    """Plot loss and accuracy curves for all models overlaid."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Training Curves — All Models", fontsize=16, fontweight="bold",
                 color="#f0f6fc")

    for model_name, hist in all_histories.items():
        color = COLORS.get(model_name, "#ffffff")
        epochs = range(1, len(hist["train_loss"]) + 1)

        # Loss
        axes[0].plot(epochs, hist["train_loss"], "-", color=color,
                     alpha=0.4, linewidth=1)
        axes[0].plot(epochs, hist["val_loss"], "-", color=color,
                     linewidth=2.5, label=f"{model_name}")

        # Accuracy
        axes[1].plot(epochs, hist["train_acc"], "-", color=color,
                     alpha=0.4, linewidth=1)
        axes[1].plot(epochs, hist["val_acc"], "-", color=color,
                     linewidth=2.5, label=f"{model_name}")

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss (solid=val, faded=train)", color="#8b949e")
    axes[0].legend(frameon=False)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy (solid=val, faded=train)", color="#8b949e")
    axes[1].legend(frameon=False)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_confusion_matrix(y_true, y_pred, idx_to_label, model_name, save_dir,
                          top_n=30):
    """Plot confusion matrix for the most frequent classes."""
    # Find top-N most frequent classes in the test set
    unique, counts = np.unique(y_true, return_counts=True)
    sorted_idx = np.argsort(-counts)[:top_n]
    top_classes = unique[sorted_idx]

    # Filter to top classes
    mask = np.isin(y_true, top_classes)
    y_t = y_true[mask]
    y_p = y_pred[mask]

    # Remap indices to consecutive
    class_names = [idx_to_label.get(int(c), str(c)) for c in top_classes]
    cm = confusion_matrix(y_t, y_p, labels=top_classes)

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, linewidths=0.5, linecolor="#30363d",
        cbar_kws={"shrink": 0.8},
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_name}\n(Top {top_n} classes)",
                 fontsize=14, fontweight="bold", color="#f0f6fc")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)

    plt.tight_layout()
    path = os.path.join(save_dir, f"confusion_matrix_{model_name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_per_class_f1(y_true, y_pred, idx_to_label, model_name, save_dir):
    """Bar chart of per-class F1 scores."""
    report = classification_report(
        y_true, y_pred, output_dict=True, zero_division=0
    )

    class_f1 = {}
    for key, val in report.items():
        if key.isdigit():
            label = idx_to_label.get(int(key), key)
            class_f1[label] = val["f1-score"] * 100

    if not class_f1:
        return

    # Sort by F1
    sorted_items = sorted(class_f1.items(), key=lambda x: x[1], reverse=True)
    names = [x[0] for x in sorted_items]
    f1s = [x[1] for x in sorted_items]

    fig, ax = plt.subplots(figsize=(14, max(8, len(names) * 0.25)))

    # Color by F1 score
    colors = []
    for f in f1s:
        if f >= 80:
            colors.append("#56d364")
        elif f >= 50:
            colors.append("#e3b341")
        else:
            colors.append("#f85149")

    bars = ax.barh(range(len(names)), f1s, color=colors, edgecolor="#30363d",
                   linewidth=0.5, height=0.7)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("F1 Score (%)")
    ax.set_title(f"Per-Class F1 Score — {model_name}",
                 fontsize=14, fontweight="bold", color="#f0f6fc")
    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.3)

    # Value labels
    for bar, val in zip(bars, f1s):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}", va="center", fontsize=7, color="#8b949e")

    plt.tight_layout()
    path = os.path.join(save_dir, f"per_class_f1_{model_name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_model_comparison(all_metrics, save_dir):
    """Bar chart comparing key metrics across models."""
    metrics_to_plot = [
        ("accuracy", "Accuracy"),
        ("top5_accuracy", "Top-5 Accuracy"),
        ("f1_macro", "F1 (Macro)"),
        ("precision_macro", "Precision (Macro)"),
        ("recall_macro", "Recall (Macro)"),
    ]

    model_names = list(all_metrics.keys())
    n_metrics = len(metrics_to_plot)
    x = np.arange(n_metrics)
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 6))

    for i, model_name in enumerate(model_names):
        values = [all_metrics[model_name].get(m[0], 0) for m in metrics_to_plot]
        color = COLORS.get(model_name, "#ffffff")
        bars = ax.bar(x + i * width, values, width, label=model_name,
                      color=color, edgecolor="#30363d", linewidth=0.5)
        # Value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=8,
                    color="#8b949e")

    ax.set_ylabel("Score (%)")
    ax.set_title("Model Comparison — Test Set Metrics",
                 fontsize=14, fontweight="bold", color="#f0f6fc")
    ax.set_xticks(x + width)
    ax.set_xticklabels([m[1] for m in metrics_to_plot])
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, 105)

    plt.tight_layout()
    path = os.path.join(save_dir, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_sample_predictions(model, test_loader, idx_to_label, model_name,
                            save_dir, device, n_samples=16):
    """Show sample predictions with confidence."""
    model.eval()
    images_shown = []
    preds_shown = []
    labels_shown = []
    confs_shown = []

    with torch.no_grad():
        for images, labels in test_loader:
            images_dev = images.to(device)
            outputs = model(images_dev)
            probs = torch.softmax(outputs, dim=1)
            confs, pred_indices = probs.max(dim=1)

            for i in range(images.size(0)):
                if len(images_shown) >= n_samples:
                    break
                images_shown.append(images[i])
                preds_shown.append(pred_indices[i].item())
                labels_shown.append(labels[i].item())
                confs_shown.append(confs[i].item())

            if len(images_shown) >= n_samples:
                break

    # Plot
    ncols = 4
    nrows = (n_samples + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, nrows * 3.5))
    fig.suptitle(f"Sample Predictions — {model_name}",
                 fontsize=16, fontweight="bold", color="#f0f6fc")

    for i, ax in enumerate(axes.flat):
        if i < len(images_shown):
            img = images_shown[i].squeeze().numpy()
            # Denormalize
            img = img * 0.5 + 0.5
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)

            true_label = idx_to_label.get(labels_shown[i], "?")
            pred_label = idx_to_label.get(preds_shown[i], "?")
            conf = confs_shown[i] * 100

            correct = labels_shown[i] == preds_shown[i]
            color = "#56d364" if correct else "#f85149"

            ax.set_title(
                f"True: {true_label}\nPred: {pred_label} ({conf:.0f}%)",
                fontsize=8, color=color, fontweight="bold",
            )
        ax.axis("off")

    plt.tight_layout()
    path = os.path.join(save_dir, f"sample_predictions_{model_name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─── Main Evaluation Pipeline ───────────────────────────────────────────────────

def main():
    """Evaluate all trained models and generate comprehensive results."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)

    print(f"Device: {DEVICE}")

    # Load data
    (train_loader, val_loader, test_loader,
     label_to_idx, idx_to_label, num_classes) = get_dataloaders()

    # Load training histories
    all_histories = {}
    for model_name in ["CustomCNN", "HybridCNN_BiLSTM", "EfficientNet_B0"]:
        hist_path = os.path.join(METRICS_DIR, f"{model_name}_history.json")
        if os.path.exists(hist_path):
            with open(hist_path) as f:
                all_histories[model_name] = json.load(f)

    # Plot training curves
    if all_histories:
        print("\n📈 Plotting training curves...")
        plot_training_curves(all_histories, PLOTS_DIR)

    # Evaluate each model
    all_metrics = {}
    models = get_all_models(num_classes)

    for model_name, model in models.items():
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{model_name}_best.pth")
        if not os.path.exists(checkpoint_path):
            print(f"\n⚠️  No checkpoint found for {model_name}, skipping.")
            continue

        print(f"\n{'='*60}")
        print(f"  EVALUATING: {model_name}")
        print(f"{'='*60}")

        # Load best checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE,
                                weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(DEVICE)
        print(f"  Loaded checkpoint from epoch {checkpoint['epoch']} "
              f"(val acc: {checkpoint['val_acc']:.2f}%)")

        # Get predictions
        y_true, y_pred, y_probs = evaluate_model(model, test_loader, DEVICE)

        # Compute metrics
        metrics = compute_metrics(y_true, y_pred, y_probs, num_classes)
        all_metrics[model_name] = metrics

        print(f"\n  Test Results:")
        print(f"    Accuracy:        {metrics['accuracy']:.2f}%")
        print(f"    Top-5 Accuracy:  {metrics['top5_accuracy']:.2f}%")
        print(f"    F1 (Macro):      {metrics['f1_macro']:.2f}%")
        print(f"    F1 (Weighted):   {metrics['f1_weighted']:.2f}%")
        print(f"    Precision (M):   {metrics['precision_macro']:.2f}%")
        print(f"    Recall (M):      {metrics['recall_macro']:.2f}%")

        # Per-model plots
        print(f"\n  📊 Generating plots for {model_name}...")
        plot_confusion_matrix(y_true, y_pred, idx_to_label, model_name,
                              PLOTS_DIR)
        plot_per_class_f1(y_true, y_pred, idx_to_label, model_name, PLOTS_DIR)
        plot_sample_predictions(model, test_loader, idx_to_label, model_name,
                                PLOTS_DIR, DEVICE)

        # Save classification report
        report = classification_report(
            y_true, y_pred,
            target_names=[idx_to_label.get(i, str(i)) for i in range(num_classes)],
            zero_division=0
        )
        report_path = os.path.join(METRICS_DIR,
                                   f"classification_report_{model_name}.txt")
        with open(report_path, "w") as f:
            f.write(report)
        print(f"  Saved: {report_path}")

    # Cross-model comparison
    if len(all_metrics) > 1:
        print(f"\n📊 Plotting model comparison...")
        plot_model_comparison(all_metrics, PLOTS_DIR)

    # Save final metrics JSON
    metrics_path = os.path.join(METRICS_DIR, "test_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\n  Saved all metrics to: {metrics_path}")

    # Print comparison table
    print(f"\n{'='*80}")
    print("  FINAL MODEL COMPARISON (Test Set)")
    print(f"{'='*80}")
    print(f"  {'Model':25s} │ {'Acc':>6s} │ {'Top-5':>6s} │ "
          f"{'F1(M)':>6s} │ {'Prec(M)':>7s} │ {'Rec(M)':>6s} │ {'Time':>6s}")
    print(f"  {'─'*25}─┼{'─'*8}┼{'─'*8}┼{'─'*8}┼{'─'*9}┼{'─'*8}┼{'─'*8}")

    for model_name, m in all_metrics.items():
        hist = all_histories.get(model_name, {})
        time_s = hist.get("total_time_seconds", 0)
        print(f"  {model_name:25s} │ {m['accuracy']:5.2f}% │ "
              f"{m['top5_accuracy']:5.2f}% │ {m['f1_macro']:5.2f}% │ "
              f"{m['precision_macro']:6.2f}% │ {m['recall_macro']:5.2f}% │ "
              f"{time_s:5.1f}s")

    print(f"{'='*80}")


if __name__ == "__main__":
    main()
