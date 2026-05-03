"""
Evaluation metrics for multi-label music tagging.

All functions operate on numpy arrays so they can be called both during training
(after moving tensors to CPU/numpy) and during offline analysis.

Exports
-------
compute_metrics(y_true, y_prob, tag_names, threshold)
    → dict with 'per_tag' and 'macro' sub-dicts

print_results(results, title, file)
    Pretty-prints the output of compute_metrics().

Usage
-----
    from src.evaluate import compute_metrics, print_results
    from src.dataset  import INSTRUMENT_TAGS

    results = compute_metrics(y_true, y_prob, tag_names=INSTRUMENT_TAGS)
    print_results(results, title='Instrument CNN — Test Set')
"""

import warnings
from typing import Optional

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ---------------------------------------------------------------------------
# Core metric computation
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true:     np.ndarray,
    y_prob:     np.ndarray,
    tag_names:  Optional[list] = None,
    threshold:  float          = 0.5,
) -> dict:
    """
    Compute PR-AUC, ROC-AUC, F1, precision, and recall for multi-label output.

    Parameters
    ----------
    y_true : np.ndarray, shape (n_samples, n_classes)
        Ground-truth binary labels.
    y_prob : np.ndarray, shape (n_samples, n_classes)
        Predicted probabilities in [0, 1].  If logits are passed they are
        converted via sigmoid automatically (values outside [0, 1] detected).
    tag_names : list[str], optional
        Class names for the 'per_tag' dict keys.  Defaults to 'class_0', ...
    threshold : float
        Decision threshold for F1/precision/recall (default 0.5).

    Returns
    -------
    dict with structure:
        {
          'per_tag': {
              'piano': {'pr_auc': float, 'roc_auc': float, 'f1': float,
                        'precision': float, 'recall': float},
              ...
          },
          'macro': {'pr_auc': float, 'roc_auc': float, 'f1': float,
                    'precision': float, 'recall': float},
        }

    Notes
    -----
    * Classes with fewer than two distinct values in y_true (e.g. all zeros in
      the test split) are excluded from per-tag ROC-AUC and from the macro
      averages for that metric.  A warning is printed for each such class.
    * PR-AUC for a class with no positive examples is 0.0 (sklearn behaviour).
    """
    y_true = np.asarray(y_true, dtype=np.float32)
    y_prob = np.asarray(y_prob, dtype=np.float32)

    # Auto-convert logits → probabilities
    if y_prob.min() < 0.0 or y_prob.max() > 1.0:
        y_prob = 1.0 / (1.0 + np.exp(-y_prob))  # sigmoid

    n_classes = y_true.shape[1]
    if tag_names is None:
        tag_names = [f'class_{i}' for i in range(n_classes)]

    y_pred = (y_prob >= threshold).astype(np.float32)

    per_tag = {}
    pr_aucs, roc_aucs = [], []

    for i, name in enumerate(tag_names):
        col_true = y_true[:, i]
        col_prob = y_prob[:, i]
        col_pred = y_pred[:, i]

        # PR-AUC — well-defined even for all-negative columns (returns 0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pr_auc = float(average_precision_score(col_true, col_prob))
        pr_aucs.append(pr_auc)

        # ROC-AUC — undefined when only one class is present
        n_pos = col_true.sum()
        n_neg = len(col_true) - n_pos
        if n_pos == 0 or n_neg == 0:
            warnings.warn(
                f"Tag '{name}' has only one class in y_true "
                f"(pos={int(n_pos)}, neg={int(n_neg)}). "
                "ROC-AUC set to NaN and excluded from macro average.",
                UserWarning,
                stacklevel=2,
            )
            roc_auc = float('nan')
        else:
            roc_auc = float(roc_auc_score(col_true, col_prob))
            roc_aucs.append(roc_auc)

        # Threshold-based metrics — zero_division=0 avoids division errors
        f1        = float(f1_score(col_true,        col_pred, zero_division=0))
        precision = float(precision_score(col_true, col_pred, zero_division=0))
        recall    = float(recall_score(col_true,    col_pred, zero_division=0))

        per_tag[name] = dict(
            pr_auc    = pr_auc,
            roc_auc   = roc_auc,
            f1        = f1,
            precision = precision,
            recall    = recall,
        )

    # Macro averages
    # F1/precision/recall: sklearn macro already handles zero_division
    macro_f1        = float(f1_score(y_true,        y_pred, average='macro', zero_division=0))
    macro_precision = float(precision_score(y_true, y_pred, average='macro', zero_division=0))
    macro_recall    = float(recall_score(y_true,    y_pred, average='macro', zero_division=0))

    # PR-AUC / ROC-AUC: mean over valid classes only
    macro_pr_auc  = float(np.mean(pr_aucs))
    macro_roc_auc = float(np.mean(roc_aucs)) if roc_aucs else float('nan')

    macro = dict(
        pr_auc    = macro_pr_auc,
        roc_auc   = macro_roc_auc,
        f1        = macro_f1,
        precision = macro_precision,
        recall    = macro_recall,
    )

    return dict(per_tag=per_tag, macro=macro)


# ---------------------------------------------------------------------------
# Pretty printer
# ---------------------------------------------------------------------------

def print_results(results: dict, title: str = '', file=None) -> None:
    """
    Print the output of compute_metrics() in a readable table.

    Parameters
    ----------
    results : dict
        Return value of compute_metrics().
    title : str
        Optional heading printed above the table.
    file : file-like, optional
        Output stream (default stdout).
    """
    import sys
    out = file or sys.stdout

    def _fmt(v):
        return f'{v:.4f}' if not np.isnan(v) else '  NaN '

    header = f'{"Tag":<16}  {"PR-AUC":>8}  {"ROC-AUC":>8}  {"F1":>8}  {"Precision":>9}  {"Recall":>8}'
    sep    = '-' * len(header)

    if title:
        print(f'\n{"=" * len(header)}', file=out)
        print(f' {title}', file=out)
        print('=' * len(header), file=out)

    print(header, file=out)
    print(sep,    file=out)

    for tag, m in results['per_tag'].items():
        print(
            f'{tag:<16}  '
            f'{_fmt(m["pr_auc"]):>8}  '
            f'{_fmt(m["roc_auc"]):>8}  '
            f'{_fmt(m["f1"]):>8}  '
            f'{_fmt(m["precision"]):>9}  '
            f'{_fmt(m["recall"]):>8}',
            file=out,
        )

    print(sep, file=out)

    mac = results['macro']
    print(
        f'{"MACRO":<16}  '
        f'{_fmt(mac["pr_auc"]):>8}  '
        f'{_fmt(mac["roc_auc"]):>8}  '
        f'{_fmt(mac["f1"]):>8}  '
        f'{_fmt(mac["precision"]):>9}  '
        f'{_fmt(mac["recall"]):>8}',
        file=out,
    )
    print(sep, file=out)
