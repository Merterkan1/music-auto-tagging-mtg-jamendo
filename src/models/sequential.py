"""
Combined B — Sequential Transfer

Uses a *frozen*, pretrained `InstrumentCNN` (Model A) as an off-the-shelf
embedding extractor and feeds those embeddings — alongside features from a
trainable mood CRNN frontend — into a small classifier head that predicts
mood/theme tags.

Why sequential transfer rather than multi-task
----------------------------------------------
MTG-Jamendo has very sparse cross-task annotation: only 175 tracks carry
*both* instrument and mood/theme labels.  A multi-task model is therefore
limited to 139 train tracks.  Sequential transfer instead:

* uses the **full mood subset** (3123 train tracks),
* injects instrument information through the frozen instrument embedding,
* never needs both label types on the same track at training time.

Input  : (batch, 1, 96, 1406)   — single-channel mel spectrogram crop
Output : (batch, 10)             — per-mood sigmoid probabilities
Loss   : Binary cross-entropy (BCEWithLogitsLoss — logits returned)

Architecture
------------
                                       ┌────────────────────────┐
        spec ─────────────────────────►│ InstrumentCNN.embed()  │── (B, 256) ──┐
                                       │  (frozen, eval mode)   │              │
                                       └────────────────────────┘              │
                                       ┌────────────────────────┐              ├─ concat ─► FC head ─► (B, 10)
        spec ─────────────────────────►│ MoodCRNN.embed()       │── (B, 256) ──┘
                                       │  (trainable)           │
                                       └────────────────────────┘

The instrument branch is wrapped in `torch.no_grad()` and kept in eval mode
even when the parent module is in train mode, so its BatchNorm running
statistics are never updated by the mood optimisation.
"""

from typing import Optional

import torch
import torch.nn as nn

from src.models.cnn  import InstrumentCNN
from src.models.crnn import MoodCRNN


class SequentialMoodModel(nn.Module):
    """
    Sequential transfer mood/theme model.

    Parameters
    ----------
    instrument_cnn : InstrumentCNN
        A pretrained `InstrumentCNN` instance.  Its weights are frozen and
        its BatchNorm layers kept in eval mode for the entire training run.
    num_classes : int
        Number of mood/theme tags (default 10).
    gru_hidden : int
        Hidden size per GRU direction in the mood CRNN frontend (default 128).
    gru_layers : int
        Number of stacked GRU layers (default 2).
    dropout : float
        Dropout used by the mood CRNN frontend and the classifier head
        (default 0.3).
    freeze_instrument : bool
        If True (default), set requires_grad=False on every instrument-CNN
        parameter and keep that submodule in eval mode.
    """

    def __init__(
        self,
        instrument_cnn:    InstrumentCNN,
        num_classes:       int   = 10,
        gru_hidden:        int   = 128,
        gru_layers:        int   = 2,
        dropout:           float = 0.3,
        freeze_instrument: bool  = True,
    ):
        super().__init__()

        self.instrument_cnn   = instrument_cnn
        self.freeze_instrument = freeze_instrument

        if freeze_instrument:
            for param in self.instrument_cnn.parameters():
                param.requires_grad = False
            self.instrument_cnn.eval()

        # Trainable mood CRNN frontend.  We use only its embed() method, so
        # the unused .classifier inside it is harmless dead weight (kept for
        # symmetry with MoodCRNN; gradient won't flow through it).
        self.mood_crnn = MoodCRNN(
            num_classes = num_classes,
            gru_hidden  = gru_hidden,
            gru_layers  = gru_layers,
            dropout     = dropout,
        )

        # Embedding dims — keep these as attributes so downstream code can
        # introspect without re-deriving.
        self.instrument_dim = 256                 # InstrumentCNN.embed output
        self.mood_dim       = 2 * gru_hidden      # MoodCRNN.embed   output
        combined_dim        = self.instrument_dim + self.mood_dim

        # Classifier head — same shape pattern as the standalone models so
        # the only structural difference is the wider input layer.
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(combined_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.6),
            nn.Linear(128, num_classes),
            # Logits — apply sigmoid at inference, BCEWithLogitsLoss at train
        )

        self._init_classifier()

    # ------------------------------------------------------------------
    # Init only the new parameters; pretrained submodules keep their weights
    # ------------------------------------------------------------------

    def _init_classifier(self):
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    # Keep frozen submodule in eval mode regardless of parent train/eval
    # ------------------------------------------------------------------

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_instrument:
            self.instrument_cnn.eval()
        return self

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor, shape (batch, 1, 96, 1406)

        Returns
        -------
        logits : torch.Tensor, shape (batch, num_classes)
        """
        # Instrument branch — frozen, no gradient bookkeeping needed.
        if self.freeze_instrument:
            with torch.no_grad():
                inst_emb = self.instrument_cnn.embed(x)   # (B, 256)
        else:
            inst_emb = self.instrument_cnn.embed(x)

        # Mood branch — trainable.
        mood_emb = self.mood_crnn.embed(x)                # (B, 2 * gru_hidden)

        combined = torch.cat([mood_emb, inst_emb], dim=1) # (B, 512)
        logits   = self.classifier(combined)              # (B, num_classes)
        return logits


# ---------------------------------------------------------------------------
# Convenience loader
# ---------------------------------------------------------------------------

def load_pretrained_instrument_cnn(
    checkpoint_path: str,
    device:          torch.device,
    num_classes:     int   = 6,
    dropout:         float = 0.5,
) -> InstrumentCNN:
    """
    Build an `InstrumentCNN` and load weights from a checkpoint file saved
    by `src.train.train()`.  Returns the model on `device`, in eval mode.

    Used by `notebooks/07_train_sequential.ipynb` to plug the trained
    Model A into `SequentialMoodModel`.
    """
    model      = InstrumentCNN(num_classes=num_classes, dropout=dropout)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state'])
    model.to(device)
    model.eval()
    return model
