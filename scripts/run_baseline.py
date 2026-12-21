"""Run full Baseline (PDF Sec 4.3) vs Enriched 360 feature comparison across
Logistic Regression, HistGradientBoosting, and XGBoost with Match-Grouped CV, LOTO,
VIF + Odds Ratios (with 95% CIs), and out-of-fold permutation importance.

Example usage:
    python scripts/run_baseline.py --dataset data/processed/decision_points_main_r5m_w3s_cd2s.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.modeling import (
    ENRICHED_CATEGORICAL_FEATURES,
    ENRICHED_LOGREG_BINARY_FEATURES,
    ENRICHED_LOGREG_CONTINUOUS_FEATURES,
    ENRICHED_TREE_NUMERIC_FEATURES,
    build_hgb_pipeline,
    build_logistic_pipeline,
    build_xgb_pipeline,
    compute_cv_permutation_importance,
    compute_vif_table,
    evaluate_model_cv,
    evaluate_model_loto,
    extract_logistic_odds_ratios,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Baseline vs Enriched 360 models with grouped CV & LOTO")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to Parquet decision-point dataset")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of match-grouped CV folds")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "modeling")
    return parser.parse_args()


def _has_xgboost() -> bool:
    try:
        import xgboost  # noqa: F401
        return True
    except ImportError:
        return False


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.dataset)
    print(f"Loaded {len(df):,} rows from {args.dataset} (positive rate: {100.0 * df['label'].mean():.2f}%)\n")

    has_enriched = all(c in df.columns for c in ENRICHED_TREE_NUMERIC_FEATURES + ENRICHED_CATEGORICAL_FEATURES)

    configs = [
        ("Baseline PDF", "LogReg (unweighted)", lambda: build_logistic_pipeline(), False),
        ("Baseline PDF", "LogReg (balanced)", lambda: build_logistic_pipeline(), True),
        ("Baseline PDF", "HistGB (unweighted)", lambda: build_hgb_pipeline(), False),
    ]
    if _has_xgboost():
        configs.append(("Baseline PDF", "XGBoost (unweighted)", lambda: build_xgb_pipeline(), False))

    if has_enriched:
        configs.extend(
            [
                (
                    "Enriched 360",
                    "LogReg (unweighted)",
                    lambda: build_logistic_pipeline(
                        continuous_features=ENRICHED_LOGREG_CONTINUOUS_FEATURES,
                        binary_features=ENRICHED_LOGREG_BINARY_FEATURES,
                        categorical_features=ENRICHED_CATEGORICAL_FEATURES,
                    ),
                    False,
                ),
                (
                    "Enriched 360",
                    "HistGB (unweighted)",
                    lambda: build_hgb_pipeline(
                        numeric_features=ENRICHED_TREE_NUMERIC_FEATURES,
                        categorical_features=ENRICHED_CATEGORICAL_FEATURES,
                    ),
                    False,
                ),
            ]
        )
        if _has_xgboost():
            configs.extend(
                [
                    (
                        "Enriched 360",
                        "XGBoost (unweighted)",
                        lambda: build_xgb_pipeline(
                            numeric_features=ENRICHED_TREE_NUMERIC_FEATURES,
                            categorical_features=ENRICHED_CATEGORICAL_FEATURES,
                        ),
                        False,
                    ),
                    (
                        "Enriched 360",
                        "XGBoost (balanced)",
                        lambda: build_xgb_pipeline(
                            numeric_features=ENRICHED_TREE_NUMERIC_FEATURES,
                            categorical_features=ENRICHED_CATEGORICAL_FEATURES,
                        ),
                        True,
                    ),
                ]
            )

    cv_rows = []
    for tier, name, factory, bal in configs:
        overall, _, _ = evaluate_model_cv(df, factory, n_splits=args.n_splits, balance_classes=bal)
        overall["feature_set"] = tier
        overall["model"] = name
        cv_rows.append(overall)

    cv_df = pd.DataFrame(cv_rows)[
        ["feature_set", "model", "roc_auc", "pr_auc", "log_loss", "brier_score", "n_samples", "n_positives"]
    ]
    print("=== Match-Grouped CV Results (Strictly Leak-Free Pre-Decision Dataset) ===")
    print(cv_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    cv_df.to_csv(args.output_dir / "cv_results.csv", index=False)

    print("\n=== Leave-One-Tournament-Out Robustness Check ===")
    loto_models = [
        ("Baseline PDF", "LogReg", lambda: build_logistic_pipeline()),
        ("Baseline PDF", "HistGB", lambda: build_hgb_pipeline()),
    ]
    if has_enriched:
        loto_models.append(
            (
                "Enriched 360",
                "HistGB",
                lambda: build_hgb_pipeline(
                    numeric_features=ENRICHED_TREE_NUMERIC_FEATURES,
                    categorical_features=ENRICHED_CATEGORICAL_FEATURES,
                ),
            )
        )
        if _has_xgboost():
            loto_models.append(
                (
                    "Enriched 360",
                    "XGBoost",
                    lambda: build_xgb_pipeline(
                        numeric_features=ENRICHED_TREE_NUMERIC_FEATURES,
                        categorical_features=ENRICHED_CATEGORICAL_FEATURES,
                    ),
                )
            )

    loto_parts = []
    for tier, m_name, fac in loto_models:
        ldf = evaluate_model_loto(df, fac)
        ldf.insert(0, "model", m_name)
        ldf.insert(0, "feature_set", tier)
        loto_parts.append(ldf)
    loto_all = pd.concat(loto_parts, ignore_index=True)
    print(
        loto_all[
            ["feature_set", "model", "held_out_tournament", "roc_auc", "pr_auc", "log_loss", "brier_score"]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )
    loto_all.to_csv(args.output_dir / "loto_results.csv", index=False)

    print("\n=== Logistic Regression VIF & Odds Ratios (Baseline PDF Features) ===")
    print(compute_vif_table(df).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    lr = build_logistic_pipeline()
    lr.fit(df, df["label"].to_numpy(dtype=int))
    odds = extract_logistic_odds_ratios(lr, X_fit=df)
    print("\n" + odds.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    odds.to_csv(args.output_dir / "logreg_odds_ratios_baseline.csv", index=False)

    if has_enriched:
        print("\n=== Out-of-Fold Permutation Importance (PR-AUC drop, Enriched HistGB) ===")
        perm_df = compute_cv_permutation_importance(
            df,
            lambda: build_hgb_pipeline(
                numeric_features=ENRICHED_TREE_NUMERIC_FEATURES,
                categorical_features=ENRICHED_CATEGORICAL_FEATURES,
            ),
            n_splits=args.n_splits,
            scoring="average_precision",
            n_repeats=5,
        )
        print(perm_df.head(15).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
        perm_df.to_csv(args.output_dir / "permutation_importance_enriched.csv", index=False)

    print(f"\nSaved modeling outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
