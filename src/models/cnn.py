"""
Model A — Instrument CNN (self-implemented)

Architecture: stack of 2D convolutional blocks on mel spectrograms, followed by
global average pooling and a fully-connected classification head.

Input  : (batch, 1, 96, 1406)   — single-channel mel spectrogram crop
Output : (batch, 6)              — per-instrument sigmoid probabilities
Task   : Multi-label instrument tagging (piano, synthesizer, guitar, bass, strings, drums)
Loss   : Binary cross-entropy (BCEWithLogitsLoss — logits returned in training mode)

Notes
-----
* forward() returns raw logits — apply sigmoid at inference time or use
  BCEWithLogitsLoss during training (numerically more stable than BCE + sigmoid).
* embed() returns the 256-d global-average-pooled feature vector before the
  classifier head. This is used by the sequential transfer model (sequential.py).
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Building block
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """Conv2d → BatchNorm2d → ReLU → MaxPool2d."""

    def __init__(self, in_channels: int, out_channels: int, pool_size=(2, 2)):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pool_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class InstrumentCNN(nn.Module):
    """
    2D CNN for instrument tagging on mel spectrograms.

    Spatial progression (input 96 × 1406):
        Block 1:  32 channels   →  48 × 703
        Block 2:  64 channels   →  24 × 351
        Block 3: 128 channels   →  12 × 175
        Block 4: 256 channels   →   6 × 87
        Block 5: 256 channels   →   3 × 43
        Global average pool     →   1 × 1   (256-d vector)

    Parameters
    ----------
    num_classes : int
        Number of instrument tags (default 6).
    dropout : float
        Dropout probability applied before the FC head (default 0.5).
    """

    def __init__(self, num_classes: int = 6, dropout: float = 0.5):
        super().__init__()

        # --- Convolutional feature extractor ---
        self.conv_blocks = nn.Sequential(
            ConvBlock(1,   32,  pool_size=(2, 2)),   # 96×1406 → 48×703
            ConvBlock(32,  64,  pool_size=(2, 2)),   # 48×703  → 24×351
            ConvBlock(64,  128, pool_size=(2, 2)),   # 24×351  → 12×175
            ConvBlock(128, 256, pool_size=(2, 2)),   # 12×175  →  6×87
            ConvBlock(256, 256, pool_size=(2, 2)),   #  6×87   →  3×43
        )

        # Global average pooling collapses spatial dims to 1×1 regardless of
        # the exact feature map size, making the model robust to small crop
        # length variations.
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # --- Classifier head ---
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.6),   # lighter second dropout (≈0.3)
            nn.Linear(128, num_classes),
            # No sigmoid here — use BCEWithLogitsLoss during training
        )

        self._init_weights()

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract the 256-d embedding vector (before the classifier head).

        Used by the sequential transfer model to inject instrument information
        into the mood classifier.

        Parameters
        ----------
        x : torch.Tensor, shape (batch, 1, 96, T)

        Returns
        -------
        torch.Tensor, shape (batch, 256)
        """
        features = self.conv_blocks(x)          # (B, 256, 3, 43)
        pooled   = self.global_pool(features)   # (B, 256, 1, 1)
        return pooled.flatten(1)                # (B, 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass.

        Parameters
        ----------
        x : torch.Tensor, shape (batch, 1, 96, 1406)

        Returns
        -------
        logits : torch.Tensor, shape (batch, num_classes)
            Raw logits (no sigmoid). Apply torch.sigmoid() at inference.
        """
        embedding = self.embed(x)           # (B, 256)
        logits    = self.classifier(embedding)  # (B, num_classes)
        return logits
