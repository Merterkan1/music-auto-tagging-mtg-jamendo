"""
Generic training loop for all four models in this project.

The loop is model-agnostic via a `forward_fn` argument that decouples how each
model processes a batch from the shared bookkeeping (loss logging, early stopping,
checkpointing).

Exports
-------
train(model, train_loader, val_loader, criterion, optimiser, num_epochs, device,
      checkpoint_path, ...)
    Trains a model with early stopping on val PR-AUC.
    Returns a list of per-epoch metric dicts.

forward_instrument(model, batch, criterion, device)
forward_mood(model, batch, criterion, device)
    Default forward functions for single-task models.

Usage examples
--------------
Single-task (instrument CNN):

    from src.train   import train, forward_instrument
    from src.dataset import get_dataloaders
    from src.models.cnn import InstrumentCNN

    model  = InstrumentCNN().to(device)
    opt    = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit   = torch.nn.BCEWithLogitsLoss()
    history = train(
        model, train_loader, val_loader,
        criterion=crit, optimiser=opt,
        num_epochs=50, device=device,
        checkpoint_path='checkpoints/instrument_cnn_best.pt',
        forward_fn=forward_instrument,
    )

Multi-task model (pass a custom forward_fn):

    def my_multitask_forward(model, batch, criterion, device):
        spec, inst_lbl, mood_lbl = [t.to(device) for t in batch]
        inst_logits, mood_logits = model(spec)
        loss = criterion(inst_logits, inst_lbl, mood_logits, mood_lbl)
        # return combined logits + labels so PR-AUC can be computed uniformly
        logits = torch.cat([inst_logits, mood_logits], dim=1)
        labels = torch.cat([inst_lbl,    mood_lbl],    dim=1)
        return loss, logits, labels

    history = train(..., forward_fn=my_multitask_forward)
"""

import os
import time
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluate import compute_metrics

# ---------------------------------------------------------------------------
# Built-in forward functions for single-task models
# ---------------------------------------------------------------------------

def forward_instrument(
    model:     nn.Module,
    batch:     tuple,
    criterion: nn.Module,
    device:    torch.device,
) -> tuple:
    """
    Forward pass for the instrument CNN (Model A).

    Pulls spec and instrument_labels from the batch, returns
    (loss, logits, labels) — all still on device.
    """
    spec, inst_labels, _ = batch
    spec        = spec.to(device)
    inst_labels = inst_labels.to(device)
    logits      = model(spec)
    loss        = criterion(logits, inst_labels)
    return loss, logits, inst_labels


def forward_mood(
    model:     nn.Module,
    batch:     tuple,
    criterion: nn.Module,
    device:    torch.device,
) -> tuple:
    """
    Forward pass for the mood/theme CRNN (Model B) and the sequential model.

    Pulls spec and mood_labels from the batch.
    """
    spec, _, mood_labels = batch
    spec        = spec.to(device)
    mood_labels = mood_labels.to(device)
    logits      = model(spec)
    loss        = criterion(logits, mood_labels)
    return loss, logits, mood_labels


def make_forward_multitask(
    instrument_weight: float = 1.0,
    mood_weight:       float = 1.0,
):
    """
    Build a forward function for the multi-task model.

    The returned callable expects `model(spec)` to yield
    `(instrument_logits, mood_logits)` and computes a weighted sum of two
    BCEWithLogitsLosses.  For uniform reporting, the per-batch logits and
    labels returned to the training loop are concatenated along the class
    axis — so PR-AUC / ROC-AUC are computed across all 16 tags in one go.

    Parameters
    ----------
    instrument_weight : float
        Multiplier on the instrument BCE term (default 1.0).
    mood_weight : float
        Multiplier on the mood/theme BCE term (default 1.0).

    Returns
    -------
    forward_fn : callable
        Signature (model, batch, criterion, device) → (loss, logits, labels).
        `criterion` must be `nn.BCEWithLogitsLoss()` (mean reduction, no
        per-class weights — class balancing is left to the loss weights).
    """

    def _forward(model, batch, criterion, device):
        spec, inst_labels, mood_labels = batch
        spec        = spec.to(device)
        inst_labels = inst_labels.to(device)
        mood_labels = mood_labels.to(device)

        inst_logits, mood_logits = model(spec)

        loss_inst = criterion(inst_logits, inst_labels)
        loss_mood = criterion(mood_logits, mood_labels)
        loss = instrument_weight * loss_inst + mood_weight * loss_mood

        # Stack so the existing training-loop bookkeeping (which expects a
        # single (logits, labels) pair) can compute joint metrics over all
        # 16 tags at once.
        logits = torch.cat([inst_logits, mood_logits], dim=1)
        labels = torch.cat([inst_labels, mood_labels], dim=1)
        return loss, logits, labels

    return _forward


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    model:            nn.Module,
    train_loader:     DataLoader,
    val_loader:       DataLoader,
    criterion:        nn.Module,
    optimiser:        torch.optim.Optimizer,
    num_epochs:       int,
    device:           torch.device,
    checkpoint_path:  str,
    forward_fn:       Optional[Callable] = None,
    patience:         int                = 10,
    scheduler:        Optional[object]   = None,
    tag_names:        Optional[list]     = None,
    verbose:          bool               = True,
) -> list:
    """
    Train a model with early stopping based on validation PR-AUC.

    Parameters
    ----------
    model : nn.Module
        Model to train.
    train_loader : DataLoader
        Training batches — each batch is (spec, instrument_labels, mood_labels).
    val_loader : DataLoader
        Validation batches — same format as train_loader.
    criterion : nn.Module
        Loss function (e.g. BCEWithLogitsLoss for single-task models).
    optimiser : torch.optim.Optimizer
        Optimiser (e.g. Adam).
    num_epochs : int
        Maximum number of epochs.
    device : torch.device
        'cuda' or 'cpu'.
    checkpoint_path : str
        File path at which to save the best model state_dict.
        Parent directory is created automatically if it does not exist.
    forward_fn : callable, optional
        Signature: (model, batch, criterion, device) → (loss, logits, labels)
        Defaults to forward_instrument if None.
        Use forward_mood for mood/theme models.
        Provide a custom function for multi-task or sequential models.
    patience : int
        Early stopping patience in epochs (default 10).
    scheduler : LR scheduler, optional
        Called as scheduler.step() once per epoch after validation.
    tag_names : list[str], optional
        Passed to compute_metrics() for readable per-tag output.
        If None, metrics are still computed but tag names default to indices.
    verbose : bool
        Print epoch summaries (default True).

    Returns
    -------
    history : list[dict]
        One dict per epoch:
        {
          'epoch':         int,
          'train_loss':    float,
          'val_loss':      float,
          'val_pr_auc':    float,   ← primary metric used for early stopping
          'val_roc_auc':   float,
          'val_f1':        float,
          'val_precision': float,
          'val_recall':    float,
          'lr':            float,
          'epoch_time_s':  float,
        }
    """
    if forward_fn is None:
        forward_fn = forward_instrument

    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)

    best_val_pr_auc   = -1.0
    epochs_no_improve = 0
    history           = []

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        # ----------------------------------------------------------------
        # Training phase
        # ----------------------------------------------------------------
        model.train()
        train_losses = []

        for batch in train_loader:
            optimiser.zero_grad()
            loss, _, _ = forward_fn(model, batch, criterion, device)
            loss.backward()
            optimiser.step()
            train_losses.append(loss.item())

        mean_train_loss = float(np.mean(train_losses))

        # ----------------------------------------------------------------
        # Validation phase — collect all predictions before computing metrics
        # ----------------------------------------------------------------
        model.eval()
        val_losses      = []
        all_logits_list = []
        all_labels_list = []

        with torch.no_grad():
            for batch in val_loader:
                loss, logits, labels = forward_fn(model, batch, criterion, device)
                val_losses.append(loss.item())
                all_logits_list.append(logits.cpu())
                all_labels_list.append(labels.cpu())

        mean_val_loss = float(np.mean(val_losses))

        # Stack into full-dataset arrays
        all_logits = torch.cat(all_logits_list, dim=0)  # (N, C)
        all_labels = torch.cat(all_labels_list, dim=0)  # (N, C)

        # Sigmoid → probabilities for metric computation
        all_probs = torch.sigmoid(all_logits).numpy()
        all_true  = all_labels.numpy()

        metrics = compute_metrics(all_true, all_probs, tag_names=tag_names)
        mac     = metrics['macro']

        val_pr_auc    = mac['pr_auc']
        val_roc_auc   = mac['roc_auc']
        val_f1        = mac['f1']
        val_precision = mac['precision']
        val_recall    = mac['recall']

        # ----------------------------------------------------------------
        # LR scheduler step (ReduceLROnPlateau takes a metric, others don't)
        # ----------------------------------------------------------------
        current_lr = optimiser.param_groups[0]['lr']
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_pr_auc)
            else:
                scheduler.step()

        epoch_time = time.time() - t0

        # ----------------------------------------------------------------
        # Logging
        # ----------------------------------------------------------------
        record = dict(
            epoch         = epoch,
            train_loss    = mean_train_loss,
            val_loss      = mean_val_loss,
            val_pr_auc    = val_pr_auc,
            val_roc_auc   = val_roc_auc,
            val_f1        = val_f1,
            val_precision = val_precision,
            val_recall    = val_recall,
            lr            = current_lr,
            epoch_time_s  = epoch_time,
        )
        history.append(record)

        if verbose:
            print(
                f'Epoch {epoch:03d}/{num_epochs}  '
                f'train_loss={mean_train_loss:.4f}  '
                f'val_loss={mean_val_loss:.4f}  '
                f'val_PR-AUC={val_pr_auc:.4f}  '
                f'val_ROC-AUC={val_roc_auc:.4f}  '
                f'val_F1={val_f1:.4f}  '
                f'lr={current_lr:.2e}  '
                f'[{epoch_time:.1f}s]'
            )

        # ----------------------------------------------------------------
        # Checkpoint & early stopping
        # ----------------------------------------------------------------
        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc   = val_pr_auc
            epochs_no_improve = 0
            torch.save(
                {
                    'epoch':        epoch,
                    'model_state':  model.state_dict(),
                    'opt_state':    optimiser.state_dict(),
                    'val_pr_auc':   val_pr_auc,
                    'val_roc_auc':  val_roc_auc,
                    'history':      history,
                },
                checkpoint_path,
            )
            if verbose:
                print(f'  ✓ checkpoint saved (best val PR-AUC = {best_val_pr_auc:.4f})')
        else:
            epochs_no_improve += 1
            if verbose:
                print(f'  no improvement ({epochs_no_improve}/{patience})')

            if epochs_no_improve >= patience:
                if verbose:
                    print(f'\nEarly stopping at epoch {epoch}. '
                          f'Best val PR-AUC = {best_val_pr_auc:.4f}')
                break

    return history


# ---------------------------------------------------------------------------
# Checkpoint loading helper
# ---------------------------------------------------------------------------

def load_best_checkpoint(model: nn.Module, checkpoint_path: str, device: torch.device) -> dict:
    """
    Load the best saved checkpoint into model (in-place).

    Parameters
    ----------
    model : nn.Module
        Model instance with the same architecture that was saved.
    checkpoint_path : str
        Path to the .pt checkpoint file saved by train().
    device : torch.device

    Returns
    -------
    checkpoint dict (contains 'epoch', 'val_pr_auc', 'history', etc.)
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state'])
    model.to(device)
    return checkpoint
