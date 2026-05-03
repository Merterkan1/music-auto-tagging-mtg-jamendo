"""
Model B — Mood/Theme CRNN

A Convolutional Recurrent Neural Network for mood/theme tagging on mel
spectrograms.  A CNN frontend extracts local time-frequency features and
collapses the mel-frequency axis; a bidirectional GRU then summarises the
resulting feature sequence along the time axis, and a small fully-connected
head produces per-tag logits.

Input  : (batch, 1, 96, 1406)   — single-channel mel spectrogram crop
Output : (batch, 10)             — per-mood sigmoid probabilities
Task   : Multi-label mood/theme tagging (energetic, dark, film, relaxing,
         love, emotional, sad, happy, epic, meditative)
Loss   : Binary cross-entropy (BCEWithLogitsLoss — logits returned)

Why a CRNN for mood
-------------------
Mood/theme labels depend on how a track evolves over time — build-ups,
dynamics, and long-range repetition all matter.  A pure CNN with global
average pooling discards that temporal structure, whereas a recurrent
layer running over CNN feature frames preserves it.  This is the standard
design choice (Choi et al., 2017) for music auto-tagging tasks where the
label is a property of the *whole* 30-second clip rather than a single
time-frequency patch.

Notes
-----
* forward() returns raw logits — apply sigmoid at inference, or use
  BCEWithLogitsLoss during training (numerically more stable).
* embed() returns the 2·GRU_hidden feature vector after the recurrent
  layer but before the classifier head.  Useful for the sequential
  transfer / multi-task experiments.
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Building block (shared structure with Model A for consistency)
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

class MoodCRNN(nn.Module):
    """
    CNN frontend + bidirectional GRU for mood/theme tagging.

    Spatial progression (input 96 × 1406):
        Block 1:  64 channels, pool (2,2) →  48 × 703
        Block 2: 128 channels, pool (2,2) →  24 × 351
        Block 3: 128 channels, pool (2,2) →  12 × 175
        Block 4: 128 channels, pool (3,2) →   4 ×  87
        Block 5: 128 channels, pool (4,2) →   1 ×  43

    After Block 5 the frequency axis is fully collapsed, leaving a
    (B, 128, 43) tensor which is re-shaped to (B, 43, 128) and fed to a
    bidirectional GRU operating along the 43-step time axis.

    Parameters
    ----------
    num_classes : int
        Number of mood/theme tags (default 10).
    gru_hidden : int
        Hidden size of each GRU direction (default 128 → 256 total).
    gru_layers : int
        Number of stacked GRU layers (default 2).
    dropout : float
        Dropout probability used in the GRU stack (between layers) and
        before the classifier head (default 0.3).
    """

    def __init__(
        self,
        num_classes: int = 10,
        gru_hidden:  int = 128,
        gru_layers:  int = 2,
        dropout:     float = 0.3,
    ):
        super().__init__()

        # --- Convolutional frontend ---
        # Frequency axis is pooled down to 1 so the GRU sees a pure time series
        # of CNN feature vectors.  Time pooling is kept at (·, 2) throughout so
        # 43 frames remain for the RNN — enough to capture long-range structure
        # without making the sequence so long that training slows down.
        self.conv_blocks = nn.Sequential(
            ConvBlock(1,   64,  pool_size=(2, 2)),   # 96×1406 → 48×703
            ConvBlock(64,  128, pool_size=(2, 2)),   # 48×703  → 24×351
            ConvBlock(128, 128, pool_size=(2, 2)),   # 24×351  → 12×175
            ConvBlock(128, 128, pool_size=(3, 2)),   # 12×175  →  4×87
            ConvBlock(128, 128, pool_size=(4, 2)),   #  4×87   →  1×43
        )

        self.cnn_out_channels = 128
        self.gru_hidden       = gru_hidden

        # --- Recurrent temporal aggregator ---
        # Bidirectional GRU processes the 43-step feature sequence in both
        # directions; output feature dim = 2 · gru_hidden.
        self.gru = nn.GRU(
            input_size    = self.cnn_out_channels,
            hidden_size   = gru_hidden,
            num_layers    = gru_layers,
            batch_first   = True,
            bidirectional = True,
            dropout       = dropout if gru_layers > 1 else 0.0,
        )

        rnn_feat_dim = 2 * gru_hidden  # bidirectional

        # --- Classifier head ---
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(rnn_feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.6),
            nn.Linear(128, num_classes),
            # No sigmoid — use BCEWithLogitsLoss during training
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
            elif isinstance(m, nn.GRU):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract the temporal-aggregated embedding vector (before the classifier).

        Parameters
        ----------
        x : torch.Tensor, shape (batch, 1, 96, T)

        Returns
        -------
        torch.Tensor, shape (batch, 2 * gru_hidden)
        """
        # CNN frontend → (B, 128, 1, 43)
        features = self.conv_blocks(x)

        # Collapse frequency (=1) and move time to dim 1 for the GRU.
        # (B, 128, 1, 43) → (B, 128, 43) → (B, 43, 128)
        features = features.squeeze(2).transpose(1, 2)

        # Bidirectional GRU → (B, 43, 2 * gru_hidden)
        rnn_out, _ = self.gru(features)

        # Temporal mean-pooling gives a fixed-size clip embedding.
        # Mean-pool is preferred to taking only the final hidden state because
        # mood labels describe the whole clip, not its ending.
        embedding = rnn_out.mean(dim=1)  # (B, 2 * gru_hidden)
        return embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass.

        Parameters
        ----------
        x : torch.Tensor, shape (batch, 1, 96, 1406)

        Returns
        -------
        logits : torch.Tensor, shape (batch, num_classes)
            Raw logits (no sigmoid).  Apply torch.sigmoid() at inference.
        """
        embedding = self.embed(x)                  # (B, 2 * gru_hidden)
        logits    = self.classifier(embedding)     # (B, num_classes)
        return logits
