"""Logistic Regression, HistGradientBoosting, and XGBoost pipelines with CV, LOTO,
odds ratios (with 95% CIs & VIF), out-of-fold permutation importance, and SHAP.

Supports a clean two-tier feature comparison (BOTH strictly leak-free — no event_type):
  1. Proposal Section 4.3 Baseline Features (exact 6 feature groups from the proposal)
  2. Enriched StatsBomb 360 Spatial + Pre-Event Context Features (touchline distance,
     2nd-defender cover, defender-goal cosine angle, showing-outside trap, nearest passing
     outlet, prior-event ball speed & forward progression, possession elapsed time, play_pattern)
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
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

# Non-collinear parameterization for Logistic Regression:
# goal_dist_diff_m = defender_dist_to_goal_m - carrier_dist_to_goal_m avoids r ~ 0.99 collinearity.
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

# Full Section 4.3 numeric features for tree-based models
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

# Low-VIF selection for interpretable Enriched Logistic Regression
ENRICHED_LOGREG_CONTINUOUS_FEATURES: List[str] = [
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

# Backwards-compatible alias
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
) -> Pipeline:
    """Create a HistGradientBoostingClassifier pipeline."""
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
        max_depth=6,
        learning_rate=0.04,
        max_iter=350,
        min_samples_leaf=30,
        l2_regularization=2.0,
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
) -> Pipeline:
    """Create an XGBoost classifier pipeline (requires xgboost installed)."""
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
        n_estimators=350,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=25,
        reg_lambda=3.0,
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

    Returns both transformed-feature SHAP values (for beeswarm/dependence plots) and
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
        "X_transformed": X_trans_df,
        "grouped_importance": grouped_df,
    }
