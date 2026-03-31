"""
Model Architectures for Handwritten Prescription Recognition.

Three models:
  1. CustomCNN          — 4-block CNN baseline classifier
  2. HybridCNN_BiLSTM   — CNN feature extractor + BiLSTM sequence model
  3. EfficientNetClassifier — Pretrained EfficientNet-B0 fine-tuned
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 1: Custom CNN Classifier
# ═══════════════════════════════════════════════════════════════════════════════

class ConvBlock(nn.Module):
    """Conv → BatchNorm → ReLU → MaxPool block."""

    def __init__(self, in_ch, out_ch, pool=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2, 2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class CustomCNN(nn.Module):
    """
    4-block CNN classifier for medicine name recognition.
    Input: (B, 1, 64, 128) grayscale images
    Output: (B, num_classes) logits
    """

    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32),     # 64x128 → 32x64
            ConvBlock(32, 64),    # 32x64 → 16x32
            ConvBlock(64, 128),   # 16x32 → 8x16
            ConvBlock(128, 256),  # 8x16 → 4x8
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )
        self._name = "CustomCNN"

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    @property
    def name(self):
        return self._name


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 2: Hybrid CNN + BiLSTM
# ═══════════════════════════════════════════════════════════════════════════════

class HybridCNN_BiLSTM(nn.Module):
    """
    CNN extracts spatial features → reshaped as sequence → BiLSTM captures
    sequential dependencies → classifier.

    Input: (B, 1, 64, 128) grayscale images
    Output: (B, num_classes) logits
    """

    def __init__(self, num_classes, hidden_size=256, num_lstm_layers=2):
        super().__init__()

        # CNN feature extractor (lighter, preserves width dimension)
        self.cnn = nn.Sequential(
            # Block 1: 64x128 → 32x64
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 2: 32x64 → 16x32
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3: 16x32 → 8x16
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 4: 8x16 → 4x8
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),  # Pool height, keep width → 2x8
        )

        # After CNN: (B, 256, 4, 16)
        # Reshape to sequence: (B, 16, 256*4) = (B, seq_len, features)
        self.lstm_input_size = 256 * 4  # channels * remaining_height

        self.lstm = nn.LSTM(
            input_size=self.lstm_input_size,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3 if num_lstm_layers > 1 else 0,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(hidden_size * 2, 512),  # *2 for bidirectional
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )
        self._name = "HybridCNN_BiLSTM"

    def forward(self, x):
        # CNN feature extraction
        features = self.cnn(x)  # (B, 256, 2, 8)

        b, c, h, w = features.size()
        # Reshape: treat width as sequence length, (channels * height) as features
        features = features.permute(0, 3, 1, 2)  # (B, W, C, H)
        features = features.reshape(b, w, c * h)  # (B, seq_len, features)

        # BiLSTM
        lstm_out, (h_n, _) = self.lstm(features)

        # Use the last hidden states from both directions
        # h_n shape: (num_layers*2, B, hidden_size) for bidirectional
        forward_final = h_n[-2]   # Last forward layer
        backward_final = h_n[-1]  # Last backward layer
        combined = torch.cat([forward_final, backward_final], dim=1)

        # Classify
        out = self.classifier(combined)
        return out

    @property
    def name(self):
        return self._name


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 3: EfficientNet-B0 Transfer Learning
# ═══════════════════════════════════════════════════════════════════════════════

class EfficientNetClassifier(nn.Module):
    """
    Pretrained EfficientNet-B0 adapted for grayscale medicine name classification.
    - Modifies first conv to accept 1 channel (grayscale)
    - Replaces classifier head for num_classes output

    Input: (B, 1, 64, 128) grayscale images
    Output: (B, num_classes) logits
    """

    def __init__(self, num_classes):
        super().__init__()

        # Load pretrained EfficientNet-B0
        self.backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

        # Modify first conv layer to accept 1-channel grayscale input
        orig_conv = self.backbone.features[0][0]
        self.backbone.features[0][0] = nn.Conv2d(
            1, orig_conv.out_channels,
            kernel_size=orig_conv.kernel_size,
            stride=orig_conv.stride,
            padding=orig_conv.padding,
            bias=False,
        )
        # Initialize new conv with mean of original RGB weights
        with torch.no_grad():
            self.backbone.features[0][0].weight = nn.Parameter(
                orig_conv.weight.mean(dim=1, keepdim=True)
            )

        # Freeze early layers for transfer learning
        for i, block in enumerate(self.backbone.features):
            if i < 4:  # Freeze first 4 feature blocks
                for param in block.parameters():
                    param.requires_grad = False

        # Replace classifier
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )
        self._name = "EfficientNet_B0"

    def forward(self, x):
        return self.backbone(x)

    @property
    def name(self):
        return self._name


# ═══════════════════════════════════════════════════════════════════════════════
# Model Factory
# ═══════════════════════════════════════════════════════════════════════════════

def get_all_models(num_classes):
    """Return a dict of all model instances."""
    return {
        "CustomCNN": CustomCNN(num_classes),
        "HybridCNN_BiLSTM": HybridCNN_BiLSTM(num_classes),
        "EfficientNet_B0": EfficientNetClassifier(num_classes),
    }


def count_parameters(model):
    """Count trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    # Quick shape verification
    num_classes = 92
    batch = torch.randn(4, 1, 64, 128)

    for name, model in get_all_models(num_classes).items():
        out = model(batch)
        total, trainable = count_parameters(model)
        print(f"{name:25s} | Output: {out.shape} | "
              f"Total params: {total:>10,} | Trainable: {trainable:>10,}")
