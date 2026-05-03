"""
Combined A — Multi-task Model

A single shared 2D-CNN encoder branches into two task heads:
* a 6-way instrument tagger
* a 10-way mood/theme tagger

Both heads are trained jointly on the **overlap subset** — the 175 tracks
in MTG-Jamendo that carry both instrument and mood/theme annotations
(139 train / 18 val / 18 test).

Input  : (batch, 1, 96, 1406)
Output : (instrument_logits, mood_logits)
         shapes (batch, 6) and (batch, 10)
Loss   : weighted sum of two BCEWithLogitsLosses
         (defaults to 1.0 / 1.0 — both tasks weighted equally)

Why multi-task is dataset-limited here
--------------------------------------
The shared encoder needs both label types per track at training time.
MTG-Jamendo's annotation structure means only 175 tracks have both
instrument and mood/theme labels populated, so this approach trains on
roughly **9× less data** than the standalone CRNN (139 vs 3123 train
tracks).  A weak result therefore confirms the README's design rationale
that sequential transfer is the more appropriate combined approach for
this dataset.

Architecture
------------
shared encoder   : five Conv→BN→ReLU→Pool blocks (mirrors InstrumentCNN
                    so that the multi-task and standalone instrument paths
                    are directly comparable)
                  → global average pool → 256-d shared embedding
instrument head  : Dropout → Linear(256→128) → ReLU → Dropout → Linear(128→6)
mood head        : Dropout → Linear(256→128) → ReLU → Dropout → Linear(128→10)
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Building block (shared with the other models)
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
# Multi-task model
# ---------------------------------------------------------------------------

class MultiTaskModel(nn.Module):
    """
    Shared 2D-CNN encoder + two parallel classification heads.

    Parameters
    ----------
    num_instrument : int
        Number of instrument tags (default 6).
    num_mood : int
        Number of mood/theme tags (default 10).
    dropout : float
        Dropout probability used in both heads (default 0.5).
    """

    def __init__(
        self,
        num_instrument: int   = 6,
        num_mood:       int   = 10,
        dropout:        float = 0.5,
    ):
        super().__init__()

        # --- Shared encoder (same shape as InstrumentCNN.embed) ---
        self.conv_blocks = nn.Sequential(
            ConvBlock(1,   32,  pool_size=(2, 2)),
            ConvBlock(32,  64,  pool_size=(2, 2)),
            ConvBlock(64,  128, pool_size=(2, 2)),
            ConvBlock(128, 256, pool_size=(2, 2)),
            ConvBlock(256, 256, pool_size=(2, 2)),
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # --- Per-task heads ---
        def _head(out_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(256, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout * 0.6),
                nn.Linear(128, out_dim),
                # No sigmoid — use BCEWithLogitsLoss
            )

        self.head_instrument = _head(num_instrument)
        self.head_mood       = _head(num_mood)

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
        """Return the 256-d shared embedding (before either head)."""
        features = self.conv_blocks(x)
        pooled   = self.global_pool(features)
        return pooled.flatten(1)

    def forward(self, x: torch.Tensor):
        """
        Parameters
        ----------
        x : torch.Tensor, shape (batch, 1, 96, 1406)

        Returns
        -------
        inst_logits : torch.Tensor, shape (batch, num_instrument)
        mood_logits : torch.Tensor, shape (batch, num_mood)
        """
        embedding   = self.embed(x)
        inst_logits = self.head_instrument(embedding)
        mood_logits = self.head_mood(embedding)
        return inst_logits, mood_logits
