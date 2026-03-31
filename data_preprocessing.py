"""
Data Preprocessing Pipeline for Handwritten Prescription OCR.
Handles image loading, augmentation, normalization, and PyTorch DataLoaders.
"""

import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import kagglehub


# ─── Constants ──────────────────────────────────────────────────────────────────
IMG_HEIGHT = 64
IMG_WIDTH = 128
BATCH_SIZE = 32
NUM_WORKERS = 0  # Safe for macOS


def get_dataset_path():
    """Download or locate the dataset, return the root path."""
    path = kagglehub.dataset_download(
        "mamun1113/doctors-handwritten-prescription-bd-dataset"
    )
    # Navigate to the actual dataset folder (handles Unicode chars in name)
    for entry in os.listdir(path):
        candidate = os.path.join(path, entry)
        if os.path.isdir(candidate) and "dataset" in entry.lower():
            return candidate
    return path


def build_label_mapping(dataset_root):
    """
    Build a consistent label-to-index mapping from ALL splits.
    Returns: label_to_idx dict, idx_to_label dict
    """
    all_labels = set()
    for split in ["Training", "Validation", "Testing"]:
        csv_path = os.path.join(dataset_root, split,
                                f"{split.lower()}_labels.csv")
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            all_labels.update(df["MEDICINE_NAME"].dropna().unique())

    sorted_labels = sorted(all_labels)
    label_to_idx = {label: idx for idx, label in enumerate(sorted_labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    return label_to_idx, idx_to_label


# ─── Transforms ─────────────────────────────────────────────────────────────────

def get_train_transforms():
    """Augmented transforms for training."""
    return transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.RandomAffine(
            degrees=5,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05),
            shear=3,
        ),
        transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


def get_eval_transforms():
    """Clean transforms for validation/testing."""
    return transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


# ─── Dataset Class ──────────────────────────────────────────────────────────────

class PrescriptionDataset(Dataset):
    """PyTorch Dataset for handwritten prescription word images."""

    def __init__(self, dataset_root, split, label_to_idx, transform=None):
        """
        Args:
            dataset_root: Path to 'Doctor's Handwritten Prescription BD dataset'
            split: One of 'Training', 'Validation', 'Testing'
            label_to_idx: Dict mapping medicine names to integer indices
            transform: torchvision transforms
        """
        self.transform = transform
        self.label_to_idx = label_to_idx

        # Load CSV
        csv_path = os.path.join(dataset_root, split,
                                f"{split.lower()}_labels.csv")
        self.df = pd.read_csv(csv_path)

        # Build image paths
        words_dir = os.path.join(dataset_root, split,
                                 f"{split.lower()}_words")
        self.image_paths = []
        self.labels = []

        for _, row in self.df.iterrows():
            img_path = os.path.join(words_dir, str(row["IMAGE"]))
            if os.path.exists(img_path):
                medicine_name = row["MEDICINE_NAME"]
                if medicine_name in label_to_idx:
                    self.image_paths.append(img_path)
                    self.labels.append(label_to_idx[medicine_name])

        print(f"  [{split}] Loaded {len(self.image_paths)} images "
              f"across {len(set(self.labels))} classes")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        # Load and convert to grayscale
        image = Image.open(img_path).convert("L")

        if self.transform:
            image = self.transform(image)

        return image, label


# ─── DataLoader Factory ─────────────────────────────────────────────────────────

def get_dataloaders(batch_size=BATCH_SIZE):
    """
    Create train, validation, and test DataLoaders.
    Returns: train_loader, val_loader, test_loader, label_to_idx, idx_to_label, num_classes
    """
    print("=" * 60)
    print("PREPARING DATA")
    print("=" * 60)

    dataset_root = get_dataset_path()
    print(f"Dataset root: {dataset_root}")

    label_to_idx, idx_to_label = build_label_mapping(dataset_root)
    num_classes = len(label_to_idx)
    print(f"Number of classes: {num_classes}")

    # Create datasets
    train_dataset = PrescriptionDataset(
        dataset_root, "Training", label_to_idx,
        transform=get_train_transforms()
    )
    val_dataset = PrescriptionDataset(
        dataset_root, "Validation", label_to_idx,
        transform=get_eval_transforms()
    )
    test_dataset = PrescriptionDataset(
        dataset_root, "Testing", label_to_idx,
        transform=get_eval_transforms()
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    print(f"\nDataLoader summary:")
    print(f"  Train batches: {len(train_loader)} "
          f"({len(train_dataset)} samples)")
    print(f"  Val batches:   {len(val_loader)} "
          f"({len(val_dataset)} samples)")
    print(f"  Test batches:  {len(test_loader)} "
          f"({len(test_dataset)} samples)")
    print(f"  Image size:    {IMG_HEIGHT} x {IMG_WIDTH} (grayscale)")
    print(f"  Batch size:    {batch_size}")

    return (train_loader, val_loader, test_loader,
            label_to_idx, idx_to_label, num_classes)


if __name__ == "__main__":
    loaders = get_dataloaders()
    train_loader = loaders[0]
    # Verify a batch
    images, labels = next(iter(train_loader))
    print(f"\nSample batch — images: {images.shape}, labels: {labels.shape}")
    print(f"Image range: [{images.min():.3f}, {images.max():.3f}]")
