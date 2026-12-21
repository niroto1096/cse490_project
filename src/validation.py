"""Match-grouped cross-validation, leave-one-tournament-out splits, and metrics."""

from __future__ import annotations

from typing import Dict, Iterator, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold


def iter_match_grouped_cv(
    df: pd.DataFrame,
    n_splits: int = 5,
    target_col: str = "label",
    group_col: str = "match_id",
) -> Iterator[Tuple[int, np.ndarray, np.ndarray]]:
    """Yield (fold_idx, train_idx, val_idx) grouped strictly by match_id."""
    n_groups = int(df[group_col].nunique())
    effective_splits = max(2, min(int(n_splits), n_groups))
    sgkf = StratifiedGroupKFold(n_splits=effective_splits)
    y = df[target_col].to_numpy()
    groups = df[group_col].to_numpy()
    for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(df, y, groups)):
        yield fold_idx, tr_idx, va_idx


def iter_leave_one_tournament_out(
    df: pd.DataFrame,
    tournament_col: str = "tournament_slug",
) -> Iterator[Tuple[str, np.ndarray, np.ndarray]]:
    """Yield (held_out_tournament, train_idx, test_idx) across the 3 tournaments."""
    tournaments = sorted(df[tournament_col].dropna().unique())
    idx = np.arange(len(df))
    for t in tournaments:
        test_mask = (df[tournament_col] == t).to_numpy()
        yield str(t), idx[~test_mask], idx[test_mask]


def evaluate_probabilities(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute all proposal evaluation metrics from true labels and predicted probabilities."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    has_both_classes = len(np.unique(y_true)) == 2
    return {
        "n_samples": int(len(y_true)),
        "n_positives": int(y_true.sum()),
        "positive_rate": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both_classes else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both_classes else float("nan"),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
    }
