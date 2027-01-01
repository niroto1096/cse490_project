"""Logistic Regression, HistGradientBoosting, and XGBoost pipelines with CV, LOTO,
VIF-clean Odds Ratios (with 95% CIs), match-grouped hyperparameter tuning, post-hoc
calibration (Platt & Isotonic), conditional subgroup evaluation, Top-k / decile lift,
out-of-fold permutation importance, TreeSHAP, and freeze-frame case-study selection.

Supports a clean two-tier feature comparison (BOTH strictly leak-free — no event_type):
  1. Proposal Section 4.3 Baseline Features (exact 6 feature groups from the proposal)
  2. Enriched StatsBomb 360 Spatial + Pre-Event Context Features
     - For Enriched Logistic Regression, redundant goal-side collinear terms
       (defender_goal_angle_cos, goal_dist_diff_m) are pruned so EVERY predictor has VIF < 3
       and aligns cleanly with TreeSHAP while keeping binary is_goal_side unscaled (1 vs 0).
     - Tree models (HistGB & XGBoost) retain the full enriched spatial & tempo feature set.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from .validation import (
    evaluate_probabilities,
    iter_leave_one_tournament_out,
    iter_match_grouped_cv,
)

# ---------------------------------------------------------------------------
# Tier 1: Proposal Section 4.3 Baseline Feature Sets (no event_type leakage)
# ---------------------------------------------------------------------------

LOGREG_CONTINUOUS_FEATURES: List[str] = [
    "defender_dist_m",
    "carrier_dist_to_goal_m",
    "goal_dist_diff_m",
    "carrier_y_m",
    "n_def_teammates_10m",
    "n_att_opponents_10m",
    "minute_exact",
    "score_diff_defending",
]

TREE_NUMERIC_FEATURES: List[str] = [
    "defender_dist_m",
    "defender_dist_to_goal_m",
    "carrier_dist_to_goal_m",
    "goal_dist_diff_m",
    "carrier_x_m",
    "carrier_y_m",
    "n_def_teammates_10m",
    "n_att_opponents_10m",
    "is_goal_side",
    "minute_exact",
    "score_diff_defending",
]

BINARY_FEATURES: List[str] = ["is_goal_side"]

CATEGORICAL_FEATURES: List[str] = ["pitch_zone"]

# ---------------------------------------------------------------------------
# Tier 2: Enriched Leak-Free 360 Spatial + Pre-Event Context Features
# ---------------------------------------------------------------------------

# VIF-pruned Enriched Logistic Regression features (max VIF < 3):
# Drops defender_goal_angle_cos & goal_dist_diff_m (which overlapped with is_goal_side
# and caused VIF = 10.4 in the preliminary phase) while retaining unscaled is_goal_side (1 vs 0).
ENRICHED_LOGREG_CONTINUOUS_FEATURES: List[str] = [
    "defender_dist_m",
    "carrier_dist_to_goal_m",
    "dist_to_touchline_m",
    "second_defender_dist_m",
    "n_def_teammates_10m",
    "n_att_opponents_10m",
    "nearest_att_option_dist_m",
    "possession_elapsed_s",
    "prev_event_dt_s",
    "prev_ball_dx_m",
    "prev_ball_speed_mps",
    "minute_exact",
    "score_diff_defending",
]

# Legacy (pre-pruning) continuous list preserved for transparent before-vs-after VIF audit
ENRICHED_LOGREG_LEGACY_CONTINUOUS_FEATURES: List[str] = [
    "defender_dist_m",
    "carrier_dist_to_goal_m",
    "goal_dist_diff_m",
    "dist_to_touchline_m",
    "defender_goal_angle_cos",
    "second_defender_dist_m",
    "n_def_teammates_10m",
    "n_att_opponents_10m",
    "nearest_att_option_dist_m",
    "possession_elapsed_s",
    "prev_event_dt_s",
    "prev_ball_dx_m",
    "prev_ball_speed_mps",
    "minute_exact",
    "score_diff_defending",
]

ENRICHED_LOGREG_BINARY_FEATURES: List[str] = [
    "is_goal_side",
    "defender_touchline_trap",
    "in_defending_box",
]

ENRICHED_CATEGORICAL_FEATURES: List[str] = [
    "pitch_zone",
    "play_pattern",
]

ENRICHED_TREE_NUMERIC_FEATURES: List[str] = [
    # Baseline Section 4.3 features
    "defender_dist_m",
    "defender_dist_to_goal_m",
    "carrier_dist_to_goal_m",
    "goal_dist_diff_m",
    "carrier_x_m",
    "carrier_y_m",
    "n_def_teammates_10m",
    "n_att_opponents_10m",
    "is_goal_side",
    "minute_exact",
    "score_diff_defending",
    # Enriched 360 spatial geometry
    "dist_to_touchline_m",
    "dist_to_byline_m",
    "dist_from_center_y_m",
    "defender_goal_angle_cos",
    "defender_touchline_trap",
    "in_defending_box",
    "second_defender_dist_m",
    "defender_cover_gap_m",
    "n_defenders_5m",
    "n_defenders_10m_goal_side",
    "nearest_att_option_dist_m",
    "local_density_ratio_10m",
    "n_visible_defenders",
    "n_visible_attackers",
    # Enriched strictly pre-event possession kinematics
    "possession_elapsed_s",
    "prev_event_dt_s",
    "prev_ball_dx_m",
    "prev_ball_speed_mps",
    "is_second_half_or_et",
]

NUMERIC_FEATURES: List[str] = TREE_NUMERIC_FEATURES


def build_logistic_pipeline(
    continuous_features: Sequence[str] = LOGREG_CONTINUOUS_FEATURES,
    binary_features: Sequence[str] = BINARY_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
    class_weight: Optional[str] = None,
    C: float = 1.0,
    scale_continuous: bool = True,
) -> Pipeline:
    """Create a Logistic Regression pipeline with unscaled binary indicators and clean OHE."""
    cont_list = list(continuous_features)
    bin_list = list(binary_features)
    cat_list = list(categorical_features)

    transformers = []
    if cont_list:
        transformers.append(
            ("num", StandardScaler() if scale_continuous else "passthrough", cont_list)
        )
    if bin_list:
        transformers.append(("bin", "passthrough", bin_list))
    if cat_list:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False),
                cat_list,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    clf = LogisticRegression(
        C=C,
        class_weight=class_weight,
        max_iter=2000,
        solver="lbfgs",
    )
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def build_hgb_pipeline(
    numeric_features: Sequence[str] = TREE_NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
    class_weight: Optional[str] = None,
    random_state: int = 42,
    max_depth: int = 6,
    learning_rate: float = 0.04,
    max_iter: int = 350,
    min_samples_leaf: int = 30,
    l2_regularization: float = 2.0,
    max_leaf_nodes: int = 31,
) -> Pipeline:
    """Create a HistGradientBoostingClassifier pipeline with configurable regularization."""
    transformers = [("num", "passthrough", list(numeric_features))]
    if categorical_features:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(categorical_features),
            )
        )
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    clf = HistGradientBoostingClassifier(
        max_depth=max_depth,
        max_leaf_nodes=max_leaf_nodes,
        learning_rate=learning_rate,
        max_iter=max_iter,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        class_weight=class_weight,
        random_state=random_state,
    )
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def build_xgb_pipeline(
    numeric_features: Sequence[str] = TREE_NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
    scale_pos_weight: float = 1.0,
    random_state: int = 42,
    n_jobs: int = -1,
    n_estimators: int = 350,
    max_depth: int = 5,
    learning_rate: float = 0.04,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    min_child_weight: int = 25,
    reg_lambda: float = 3.0,
    reg_alpha: float = 0.0,
) -> Pipeline:
    """Create an XGBoost classifier pipeline with configurable hyperparameters."""
    from xgboost import XGBClassifier

    transformers = [("num", "passthrough", list(numeric_features))]
    if categorical_features:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(categorical_features),
            )
        )
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    clf = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        reg_alpha=reg_alpha,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        tree_method="hist",
        random_state=random_state,
        n_jobs=n_jobs,
    )
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def _fit_with_optional_balance(
    model: Pipeline,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    balance_classes: bool = False,
) -> Pipeline:
    """Fit a pipeline, optionally applying balanced sample weights strictly on the training fold."""
    if balance_classes:
        sw = compute_sample_weight(class_weight="balanced", y=y_tr)
        model.fit(X_tr, y_tr, clf__sample_weight=sw)
    else:
        model.fit(X_tr, y_tr)
    return model


def evaluate_model_cv(
    df: pd.DataFrame,
    pipeline_factory: Callable[[], Pipeline],
    n_splits: int = 5,
    target_col: str = "label",
    group_col: str = "match_id",
    balance_classes: bool = False,
) -> Tuple[Dict[str, float], pd.DataFrame, np.ndarray]:
    """Run match-grouped StratifiedGroupKFold CV and return overall + per-fold metrics & OOF probs."""
    oof_probs = np.zeros(len(df), dtype=float)
    fold_rows: List[Dict[str, float]] = []

    y = df[target_col].to_numpy(dtype=int)
    for fold_idx, tr_idx, va_idx in iter_match_grouped_cv(
        df, n_splits=n_splits, target_col=target_col, group_col=group_col
    ):
        model = pipeline_factory()
        _fit_with_optional_balance(model, df.iloc[tr_idx], y[tr_idx], balance_classes=balance_classes)
        probs = model.predict_proba(df.iloc[va_idx])[:, 1]
        oof_probs[va_idx] = probs
        metrics = evaluate_probabilities(y[va_idx], probs)
        metrics["fold"] = fold_idx
        fold_rows.append(metrics)

    overall = evaluate_probabilities(y, oof_probs)
    return overall, pd.DataFrame(fold_rows), oof_probs


def evaluate_calibrated_model_cv(
    df: pd.DataFrame,
    pipeline_factory: Callable[[], Pipeline],
    method: str = "isotonic",
    n_splits: int = 5,
    cal_size: float = 0.20,
    balance_classes: bool = False,
    target_col: str = "label",
    group_col: str = "match_id",
    random_state: int = 42,
) -> Tuple[Dict[str, float], pd.DataFrame, np.ndarray]:
    """Run leak-free post-hoc calibration (isotonic or Platt/sigmoid) inside match-grouped CV.

    Within each outer fold, training matches are split by `group_col` into an inner fit set
    and an inner calibration set so calibrators never see outer validation matches or fit rows.
    """
    if method not in ("isotonic", "sigmoid"):
        raise ValueError(f"Unsupported calibration method: {method!r}. Use 'isotonic' or 'sigmoid'.")

    oof_cal_probs = np.zeros(len(df), dtype=float)
    fold_rows: List[Dict[str, float]] = []
    y = df[target_col].to_numpy(dtype=int)
    groups = df[group_col].to_numpy()

    for fold_idx, tr_idx, va_idx in iter_match_grouped_cv(
        df, n_splits=n_splits, target_col=target_col, group_col=group_col
    ):
        gss = GroupShuffleSplit(
            n_splits=1, test_size=cal_size, random_state=random_state + fold_idx
        )
        inner_fit_rel, inner_cal_rel = next(
            gss.split(df.iloc[tr_idx], y[tr_idx], groups[tr_idx])
        )
        fit_idx = tr_idx[inner_fit_rel]
        cal_idx = tr_idx[inner_cal_rel]

        model = pipeline_factory()
        _fit_with_optional_balance(model, df.iloc[fit_idx], y[fit_idx], balance_classes=balance_classes)

        raw_cal = np.clip(model.predict_proba(df.iloc[cal_idx])[:, 1], 1e-6, 1.0 - 1e-6)
        raw_val = np.clip(model.predict_proba(df.iloc[va_idx])[:, 1], 1e-6, 1.0 - 1e-6)

        if method == "isotonic":
            iso = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
            iso.fit(raw_cal, y[cal_idx])
            cal_probs = np.asarray(iso.predict(raw_val), dtype=float)
        else:
            # Platt scaling on log-odds
            logit_cal = np.log(raw_cal / (1.0 - raw_cal)).reshape(-1, 1)
            logit_val = np.log(raw_val / (1.0 - raw_val)).reshape(-1, 1)
            platt = LogisticRegression(C=1e6, solver="lbfgs")
            platt.fit(logit_cal, y[cal_idx])
            cal_probs = platt.predict_proba(logit_val)[:, 1]

        cal_probs = np.clip(cal_probs, 1e-6, 1.0 - 1e-6)
        oof_cal_probs[va_idx] = cal_probs
        metrics = evaluate_probabilities(y[va_idx], cal_probs)
        metrics["fold"] = fold_idx
        fold_rows.append(metrics)

    overall = evaluate_probabilities(y, oof_cal_probs)
    return overall, pd.DataFrame(fold_rows), oof_cal_probs


def tune_gbdt_grouped_cv(
    df: pd.DataFrame,
    model_family: str = "xgb",
    numeric_features: Sequence[str] = ENRICHED_TREE_NUMERIC_FEATURES,
    categorical_features: Sequence[str] = ENRICHED_CATEGORICAL_FEATURES,
    param_grid: Optional[List[Dict]] = None,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict, np.ndarray]:
    """Run disciplined match-grouped CV tuning for XGBoost or HistGB and return leaderboard + best."""
    if model_family not in ("xgb", "hgb"):
        raise ValueError("model_family must be 'xgb' or 'hgb'")

    if param_grid is None:
        if model_family == "xgb":
            param_grid = [
                {"name": "default_d5_lr04", "max_depth": 5, "learning_rate": 0.04, "n_estimators": 350, "min_child_weight": 25, "reg_lambda": 3.0, "subsample": 0.8, "colsample_bytree": 0.8},
                {"name": "shallow_d3_reg", "max_depth": 3, "learning_rate": 0.04, "n_estimators": 450, "min_child_weight": 40, "reg_lambda": 5.0, "subsample": 0.8, "colsample_bytree": 0.75},
                {"name": "balanced_d4_reg", "max_depth": 4, "learning_rate": 0.03, "n_estimators": 500, "min_child_weight": 35, "reg_lambda": 5.0, "subsample": 0.8, "colsample_bytree": 0.75},
                {"name": "d4_strong_reg", "max_depth": 4, "learning_rate": 0.03, "n_estimators": 450, "min_child_weight": 60, "reg_lambda": 10.0, "subsample": 0.75, "colsample_bytree": 0.70},
                {"name": "d5_strong_reg", "max_depth": 5, "learning_rate": 0.03, "n_estimators": 450, "min_child_weight": 50, "reg_lambda": 8.0, "subsample": 0.75, "colsample_bytree": 0.70},
                {"name": "d6_heavy_leaf", "max_depth": 6, "learning_rate": 0.025, "n_estimators": 450, "min_child_weight": 70, "reg_lambda": 10.0, "subsample": 0.75, "colsample_bytree": 0.70},
            ]
        else:
            param_grid = [
                {"name": "default_d6_leaf30", "max_depth": 6, "max_leaf_nodes": 31, "learning_rate": 0.04, "max_iter": 350, "min_samples_leaf": 30, "l2_regularization": 2.0},
                {"name": "shallow_d4_leaf15", "max_depth": 4, "max_leaf_nodes": 15, "learning_rate": 0.04, "max_iter": 450, "min_samples_leaf": 50, "l2_regularization": 5.0},
                {"name": "d5_leaf20_reg5", "max_depth": 5, "max_leaf_nodes": 20, "learning_rate": 0.03, "max_iter": 500, "min_samples_leaf": 50, "l2_regularization": 5.0},
                {"name": "d5_leaf25_reg10", "max_depth": 5, "max_leaf_nodes": 25, "learning_rate": 0.03, "max_iter": 500, "min_samples_leaf": 80, "l2_regularization": 10.0},
                {"name": "d6_leaf31_reg10", "max_depth": 6, "max_leaf_nodes": 31, "learning_rate": 0.03, "max_iter": 450, "min_samples_leaf": 70, "l2_regularization": 10.0},
            ]

    rows: List[Dict[str, object]] = []
    oof_map: Dict[str, np.ndarray] = {}
    params_map: Dict[str, Dict] = {}

    for spec in param_grid:
        cfg_name = spec["name"]
        hp = {k: v for k, v in spec.items() if k != "name"}
        if model_family == "xgb":
            fac = lambda h=hp: build_xgb_pipeline(
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                random_state=random_state,
                **h,
            )
        else:
            fac = lambda h=hp: build_hgb_pipeline(
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                random_state=random_state,
                **h,
            )
        ov, fold_df, oof = evaluate_model_cv(df, fac, n_splits=n_splits)
        row = {
            "config": cfg_name,
            "roc_auc": ov["roc_auc"],
            "roc_auc_std": float(fold_df["roc_auc"].std()),
            "pr_auc": ov["pr_auc"],
            "log_loss": ov["log_loss"],
            "brier_score": ov["brier_score"],
            **hp,
        }
        rows.append(row)
        oof_map[cfg_name] = oof
        params_map[cfg_name] = hp

    board = pd.DataFrame(rows).sort_values("log_loss", ascending=True).reset_index(drop=True)
    best_name = str(board.iloc[0]["config"])
    return board, params_map[best_name], oof_map[best_name]


def evaluate_model_loto(
    df: pd.DataFrame,
    pipeline_factory: Callable[[], Pipeline],
    target_col: str = "label",
    tournament_col: str = "tournament_slug",
    balance_classes: bool = False,
) -> pd.DataFrame:
    """Run Leave-One-Tournament-Out evaluation (train on 2 tournaments, test on 3rd)."""
    rows: List[Dict[str, object]] = []
    y = df[target_col].to_numpy(dtype=int)

    for held_out, tr_idx, te_idx in iter_leave_one_tournament_out(df, tournament_col=tournament_col):
        model = pipeline_factory()
        _fit_with_optional_balance(model, df.iloc[tr_idx], y[tr_idx], balance_classes=balance_classes)
        probs = model.predict_proba(df.iloc[te_idx])[:, 1]
        metrics: Dict[str, object] = evaluate_probabilities(y[te_idx], probs)
        metrics["held_out_tournament"] = held_out
        rows.append(metrics)

    return pd.DataFrame(rows)


def compute_topk_lift_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    top_fracs: Sequence[float] = (0.05, 0.10, 0.20, 0.30),
) -> pd.DataFrame:
    """Compute coach-friendly Precision@Top-k%, Recall/Capture@Top-k%, and Lift over base rate."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    base_rate = float(y_true.mean()) if n > 0 else 0.0
    total_pos = int(y_true.sum())
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    p_sorted = y_prob[order]

    rows = []
    for frac in top_fracs:
        k = max(1, int(round(frac * n)))
        hits = int(y_sorted[:k].sum())
        prec = hits / k
        rec = hits / max(1, total_pos)
        lift = (prec / base_rate) if base_rate > 0 else float("nan")
        rows.append(
            {
                "top_pct": int(round(frac * 100)),
                "n_flagged": k,
                "prob_threshold": float(p_sorted[k - 1]),
                "tackles_captured": hits,
                "precision_pct": 100.0 * prec,
                "recall_capture_pct": 100.0 * rec,
                "lift_vs_base": lift,
            }
        )
    return pd.DataFrame(rows)


def compute_decile_lift_table(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute risk-decile lift table (Decile 10 = highest predicted tackle risk -> Decile 1 = lowest)."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    base_rate = float(y_true.mean())
    total_pos = max(1, int(y_true.sum()))

    df_tmp = pd.DataFrame({"y": y_true, "p": y_prob})
    # Rank first to break ties deterministically across exact quantiles
    df_tmp["decile"] = pd.qcut(df_tmp["p"].rank(method="first"), q=n_bins, labels=range(1, n_bins + 1)).astype(int)

    agg = (
        df_tmp.groupby("decile", as_index=False)
        .agg(
            n_rows=("y", "count"),
            n_tackles=("y", "sum"),
            observed_rate_pct=("y", lambda s: 100.0 * s.mean()),
            mean_pred_pct=("p", lambda s: 100.0 * s.mean()),
        )
        .sort_values("decile", ascending=False)
        .reset_index(drop=True)
    )
    agg["lift_vs_base"] = (agg["observed_rate_pct"] / 100.0) / max(base_rate, 1e-9)
    agg["cum_tackle_capture_pct"] = 100.0 * agg["n_tackles"].cumsum() / total_pos
    return agg


def evaluate_conditional_subgroups(
    df: pd.DataFrame,
    y_prob: np.ndarray,
    target_col: str = "label",
) -> pd.DataFrame:
    """Evaluate observed vs. predicted tackle rates and discrimination across tactical subgroups.

    Covers:
      - Late-game clock x score state (>75' trailing, tied, leading vs <=75')
      - Phase of play (Regular Play, From Counter, From Throw In, From Free Kick, From Goal Kick)
      - Defensive risk zone (Inside Defending Box, Wide Attacking Third, Central Midfield)
      - Defensive backup state (2nd defender <=5m, 5-10m, >10m)
    """
    y_true = df[target_col].to_numpy(dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    subgroups: List[Tuple[str, str, np.ndarray]] = [
        ("Game State", "Early / Mid (min <= 75)", (df["minute_exact"] <= 75.0).to_numpy()),
        (
            "Game State",
            "Late Trailing (min > 75, diff < 0)",
            ((df["minute_exact"] > 75.0) & (df["score_diff_defending"] < 0)).to_numpy(),
        ),
        (
            "Game State",
            "Late Tied (min > 75, diff == 0)",
            ((df["minute_exact"] > 75.0) & (df["score_diff_defending"] == 0)).to_numpy(),
        ),
        (
            "Game State",
            "Late Leading (min > 75, diff > 0)",
            ((df["minute_exact"] > 75.0) & (df["score_diff_defending"] > 0)).to_numpy(),
        ),
    ]

    if "play_pattern" in df.columns:
        for pat in ["Regular Play", "From Counter", "From Throw In", "From Free Kick", "From Goal Kick"]:
            subgroups.append(("Play Pattern", pat, (df["play_pattern"] == pat).to_numpy()))

    if "in_defending_box" in df.columns and "pitch_zone" in df.columns:
        subgroups.extend(
            [
                ("Pitch Context", "Inside Defending Box", (df["in_defending_box"] == 1).to_numpy()),
                (
                    "Pitch Context",
                    "Attacking-Third Wide Channels",
                    df["pitch_zone"]
                    .isin(["carrier_att_third__left_wide", "carrier_att_third__right_wide"])
                    .to_numpy(),
                ),
                (
                    "Pitch Context",
                    "Central Midfield",
                    (df["pitch_zone"] == "middle_third__central").to_numpy(),
                ),
            ]
        )

    if "second_defender_dist_m" in df.columns:
        subgroups.extend(
            [
                ("Defensive Cover", "Close Cover (2nd def <= 5m)", (df["second_defender_dist_m"] <= 5.0).to_numpy()),
                (
                    "Defensive Cover",
                    "Moderate Cover (2nd def 5-10m)",
                    ((df["second_defender_dist_m"] > 5.0) & (df["second_defender_dist_m"] <= 10.0)).to_numpy(),
                ),
                ("Defensive Cover", "Isolated (2nd def > 10m)", (df["second_defender_dist_m"] > 10.0).to_numpy()),
            ]
        )

    rows = []
    for group_name, slice_name, mask in subgroups:
        n = int(mask.sum())
        if n < 20:
            continue
        m = evaluate_probabilities(y_true[mask], y_prob[mask])
        obs_pct = 100.0 * m["positive_rate"]
        pred_pct = 100.0 * float(y_prob[mask].mean())
        pr_lift = (m["pr_auc"] / m["positive_rate"]) if m["positive_rate"] > 0 else float("nan")
        rows.append(
            {
                "slice_group": group_name,
                "subgroup": slice_name,
                "n_rows": n,
                "n_tackles": m["n_positives"],
                "observed_rate_pct": obs_pct,
                "mean_pred_pct": pred_pct,
                "cal_gap_pp": obs_pct - pred_pct,
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "pr_lift": pr_lift,
                "brier_score": m["brier_score"],
            }
        )
    return pd.DataFrame(rows)


def test_late_game_interaction_odds(df: pd.DataFrame) -> pd.DataFrame:
    """Test whether late-game trailing/leading (>75') alters tackle odds after spatial controls."""
    work = df.copy()
    work["late_trailing"] = ((work["minute_exact"] > 75.0) & (work["score_diff_defending"] < 0)).astype(int)
    work["late_leading"] = ((work["minute_exact"] > 75.0) & (work["score_diff_defending"] > 0)).astype(int)
    work["late_tied"] = ((work["minute_exact"] > 75.0) & (work["score_diff_defending"] == 0)).astype(int)

    cont = [c for c in ENRICHED_LOGREG_CONTINUOUS_FEATURES if c not in ("minute_exact", "score_diff_defending")]
    bins = ENRICHED_LOGREG_BINARY_FEATURES + ["late_trailing", "late_leading", "late_tied"]
    pipe = build_logistic_pipeline(
        continuous_features=cont,
        binary_features=bins,
        categorical_features=ENRICHED_CATEGORICAL_FEATURES,
    )
    pipe.fit(work, work["label"].to_numpy(dtype=int))
    ors = extract_logistic_odds_ratios(pipe, X_fit=work)
    return ors[ors["feature"].str.contains("late_")].reset_index(drop=True)


def select_case_studies(
    df_val: pd.DataFrame,
    val_probs: np.ndarray,
    target_col: str = "label",
) -> pd.DataFrame:
    """Select 3 representative held-out situations for coach-facing 360 freeze-frame case studies:
      1. High-probability True Positive (predicted tackle, defender tackled)
      2. High-confidence True Negative (predicted hold, defender held — e.g. penalty box or isolated)
      3. High-probability False Positive (model predicted tackle, but defender held / carrier passed)
    """
    work = df_val.copy().reset_index(drop=True)
    work["pred_prob"] = np.asarray(val_probs, dtype=float)
    picks = []

    # 1. True Positive: high predicted prob, label == 1 (prefer visible pitch context with >=10 players)
    tp_pool = work[work[target_col] == 1]
    if "n_visible_players" in tp_pool.columns and (tp_pool["n_visible_players"] >= 10).any():
        tp_pool = tp_pool[tp_pool["n_visible_players"] >= 10]
    if not tp_pool.empty:
        tp_row = tp_pool.sort_values("pred_prob", ascending=False).iloc[0].to_dict()
        tp_row["case_role"] = "True Positive (High-Risk Tackle)"
        picks.append(tp_row)

    # 2. True Negative: very low predicted prob, label == 0 (prefer inside box or close-ish defender <= 3.5m so it's tactically interesting!)
    tn_pool = work[work[target_col] == 0]
    if "defender_dist_m" in tn_pool.columns and (tn_pool["defender_dist_m"] <= 3.0).any():
        tn_pool = tn_pool[tn_pool["defender_dist_m"] <= 3.0]
    if "in_defending_box" in tn_pool.columns and (tn_pool["in_defending_box"] == 1).any():
        tn_pool = tn_pool[tn_pool["in_defending_box"] == 1]
    if not tn_pool.empty:
        tn_row = tn_pool.sort_values("pred_prob", ascending=True).iloc[0].to_dict()
        tn_row["case_role"] = "True Negative (Tactical Hold)"
        picks.append(tn_row)

    # 3. False Positive: high predicted prob, label == 0 (instructive static-frame error case)
    fp_pool = work[work[target_col] == 0]
    if "n_visible_players" in fp_pool.columns and (fp_pool["n_visible_players"] >= 10).any():
        fp_pool = fp_pool[fp_pool["n_visible_players"] >= 10]
    if not fp_pool.empty:
        fp_row = fp_pool.sort_values("pred_prob", ascending=False).iloc[0].to_dict()
        fp_row["case_role"] = "False Positive (Static-Frame Limit)"
        picks.append(fp_row)

    return pd.DataFrame(picks)


def extract_logistic_odds_ratios(
    fitted_pipeline: Pipeline,
    X_fit: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Extract coefficients, odds ratios, and (if X_fit is given) Wald 95% CIs & p-values.

    Continuous features under StandardScaler are interpreted per +1 SD; binary ('bin__')
    and one-hot ('cat__') features are interpreted as 1 vs reference 0.
    """
    prep = fitted_pipeline.named_steps["prep"]
    clf = fitted_pipeline.named_steps["clf"]
    feature_names = list(prep.get_feature_names_out())
    coefs = clf.coef_.ravel()

    units = []
    for fn in feature_names:
        if fn.startswith("num__"):
            num_trans = dict(prep.named_transformers_).get("num")
            units.append("per +1 SD" if isinstance(num_trans, StandardScaler) else "per +1 unit")
        elif fn.startswith("bin__"):
            units.append("1 vs 0")
        else:
            units.append("vs reference")

    out = pd.DataFrame(
        {
            "feature": feature_names,
            "unit": units,
            "coef": coefs,
            "odds_ratio": np.exp(coefs),
        }
    )

    if X_fit is not None:
        X_mat = np.asarray(prep.transform(X_fit), dtype=float)
        p = np.clip(clf.predict_proba(X_mat)[:, 1], 1e-6, 1.0 - 1e-6)
        w = p * (1.0 - p)
        X_design = np.column_stack([np.ones(len(X_mat)), X_mat])
        reg = np.zeros(X_design.shape[1], dtype=float)
        if getattr(clf, "C", None) and clf.C > 0:
            reg[1:] = 1.0 / float(clf.C)
        fisher = (X_design.T * w) @ X_design + np.diag(reg)
        cov = np.linalg.pinv(fisher)
        se = np.sqrt(np.maximum(np.diag(cov)[1:], 1e-12))
        z = coefs / se
        p_vals = 2.0 * (1.0 - norm.cdf(np.abs(z)))
        out["se"] = se
        out["or_ci_low"] = np.exp(coefs - 1.96 * se)
        out["or_ci_high"] = np.exp(coefs + 1.96 * se)
        out["p_value"] = p_vals

    return out.sort_values("odds_ratio", ascending=False).reset_index(drop=True)


def compute_vif_table(
    df: pd.DataFrame,
    numeric_cols: Sequence[str] = LOGREG_CONTINUOUS_FEATURES + BINARY_FEATURES,
) -> pd.DataFrame:
    """Compute Variance Inflation Factors (VIF) to verify low multicollinearity for LogReg."""
    cols = [c for c in numeric_cols if c in df.columns]
    X = df[cols].dropna().to_numpy(dtype=float)
    X_std = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0)
    corr = np.corrcoef(X_std, rowvar=False)
    inv_corr = np.linalg.pinv(corr)
    vifs = np.diag(inv_corr)
    return (
        pd.DataFrame({"feature": cols, "vif": vifs})
        .sort_values("vif", ascending=False)
        .reset_index(drop=True)
    )


def _get_pipeline_input_cols(fitted_pipeline: Pipeline) -> List[str]:
    """Retrieve the exact raw DataFrame columns expected by a fitted ColumnTransformer pipeline."""
    prep = fitted_pipeline.named_steps["prep"]
    cols: List[str] = []
    for _, _, col_spec in prep.transformers:
        if isinstance(col_spec, (list, tuple)):
            cols.extend(list(col_spec))
        elif isinstance(col_spec, str):
            cols.append(col_spec)
    return list(dict.fromkeys(cols))


def compute_permutation_importance_df(
    fitted_pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    scoring: str = "average_precision",
    n_repeats: int = 10,
    random_state: int = 42,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Compute permutation importance on held-out raw input columns of a fitted pipeline."""
    cols = _get_pipeline_input_cols(fitted_pipeline)
    result = permutation_importance(
        fitted_pipeline,
        X_val[cols],
        y_val,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    return (
        pd.DataFrame(
            {
                "feature": cols,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def compute_cv_permutation_importance(
    df: pd.DataFrame,
    pipeline_factory: Callable[[], Pipeline],
    n_splits: int = 5,
    scoring: str = "average_precision",
    n_repeats: int = 5,
    balance_classes: bool = False,
    target_col: str = "label",
    group_col: str = "match_id",
    random_state: int = 42,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Compute out-of-fold permutation importance across match-grouped CV folds."""
    y = df[target_col].to_numpy(dtype=int)
    fold_dfs: List[pd.DataFrame] = []

    for fold_idx, tr_idx, va_idx in iter_match_grouped_cv(
        df, n_splits=n_splits, target_col=target_col, group_col=group_col
    ):
        model = pipeline_factory()
        _fit_with_optional_balance(model, df.iloc[tr_idx], y[tr_idx], balance_classes=balance_classes)
        imp = compute_permutation_importance_df(
            model,
            df.iloc[va_idx],
            y[va_idx],
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=random_state + fold_idx,
            n_jobs=n_jobs,
        )
        imp["fold"] = fold_idx
        fold_dfs.append(imp)

    combined = pd.concat(fold_dfs, ignore_index=True)
    summary = (
        combined.groupby("feature", as_index=False)
        .agg(
            importance_mean=("importance_mean", "mean"),
            importance_std=("importance_mean", "std"),
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    return summary


def compute_tree_shap_importance(
    fitted_pipeline: Pipeline,
    X_sample: pd.DataFrame,
    max_rows: int = 3000,
    random_state: int = 42,
) -> Dict[str, object]:
    """Compute TreeSHAP values for a fitted XGBoost or HistGradientBoosting pipeline.

    Returns both transformed-feature SHAP values (for beeswarm/dependence/local plots) and
    raw-feature aggregated mean(|SHAP|) where one-hot categorical columns are summed per row.
    """
    import shap

    if len(X_sample) > max_rows:
        X_eval = X_sample.sample(n=max_rows, random_state=random_state)
    else:
        X_eval = X_sample

    prep = fitted_pipeline.named_steps["prep"]
    clf = fitted_pipeline.named_steps["clf"]

    X_trans = np.asarray(prep.transform(X_eval), dtype=float)
    raw_names = [
        name.replace("num__", "").replace("bin__", "").replace("cat__", "")
        for name in prep.get_feature_names_out()
    ]
    X_trans_df = pd.DataFrame(X_trans, columns=raw_names)

    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_trans_df)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv, dtype=float)
    if sv.ndim == 3:
        sv = sv[:, :, 1]

    expected_val = explainer.expected_value
    if isinstance(expected_val, (list, np.ndarray)):
        expected_val = float(np.asarray(expected_val).ravel()[-1])
    else:
        expected_val = float(expected_val)

    input_cols = _get_pipeline_input_cols(fitted_pipeline)
    grouped_rows = []
    for col in input_cols:
        matched_idx = [
            j for j, nm in enumerate(raw_names) if nm == col or nm.startswith(f"{col}_")
        ]
        if matched_idx:
            row_sum = sv[:, matched_idx].sum(axis=1)
            grouped_rows.append(
                {
                    "feature": col,
                    "mean_abs_shap": float(np.mean(np.abs(row_sum))),
                }
            )
    grouped_df = (
        pd.DataFrame(grouped_rows)
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "shap_values": sv,
        "expected_value": expected_val,
        "X_transformed": X_trans_df,
        "grouped_importance": grouped_df,
    }


def compute_local_shap_contributions(
    fitted_pipeline: Pipeline,
    X_rows: pd.DataFrame,
) -> Tuple[List[pd.DataFrame], float]:
    """Compute per-row raw-feature TreeSHAP contributions for case-study waterfall charts."""
    res = compute_tree_shap_importance(fitted_pipeline, X_rows, max_rows=len(X_rows))
    sv = res["shap_values"]
    raw_names = list(res["X_transformed"].columns)
    input_cols = _get_pipeline_input_cols(fitted_pipeline)
    expected_val = float(res["expected_value"])

    per_row_dfs: List[pd.DataFrame] = []
    for i in range(len(X_rows)):
        items = []
        for col in input_cols:
            matched_idx = [
                j for j, nm in enumerate(raw_names) if nm == col or nm.startswith(f"{col}_")
            ]
            if matched_idx:
                val = X_rows.iloc[i][col]
                shap_c = float(sv[i, matched_idx].sum())
                items.append(
                    {
                        "feature": col,
                        "value": val,
                        "shap_value": shap_c,
                        "abs_shap": abs(shap_c),
                    }
                )
        per_row_dfs.append(
            pd.DataFrame(items).sort_values("abs_shap", ascending=False).reset_index(drop=True)
        )
    return per_row_dfs, expected_val
