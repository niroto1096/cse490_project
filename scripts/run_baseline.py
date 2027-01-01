"""Run full Final-Phase modeling evaluation: Baseline PDF vs. Enriched 360 features,
match-grouped hyperparameter tuning, post-hoc calibration (Platt & Isotonic), LOTO,
VIF-pruned Odds Ratios (VIF < 3), OOF permutation importance, conditional subgroups,
late-game interaction test, and coach-facing Top-k / decile lift metrics.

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
    ENRICHED_LOGREG_LEGACY_CONTINUOUS_FEATURES,
    ENRICHED_TREE_NUMERIC_FEATURES,
    build_hgb_pipeline,
    build_logistic_pipeline,
    build_xgb_pipeline,
    compute_cv_permutation_importance,
    compute_decile_lift_table,
    compute_topk_lift_metrics,
    compute_vif_table,
    evaluate_calibrated_model_cv,
    evaluate_conditional_subgroups,
    evaluate_model_cv,
    evaluate_model_loto,
    extract_logistic_odds_ratios,
    select_case_studies,
    test_late_game_interaction_odds,
    tune_gbdt_grouped_cv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Final-Phase modeling, tuning, calibration, lift & subgroups")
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
    y = df["label"].to_numpy(dtype=int)
    print(f"Loaded {len(df):,} rows from {args.dataset} (positive rate: {100.0 * y.mean():.2f}%)\n")

    has_enriched = all(c in df.columns for c in ENRICHED_TREE_NUMERIC_FEATURES + ENRICHED_CATEGORICAL_FEATURES)
    has_xgb = _has_xgboost()

    # 1. Baseline vs Enriched CV
    base_lr_ov, _, oof_base_lr = evaluate_model_cv(df, lambda: build_logistic_pipeline(), n_splits=args.n_splits)
    cv_rows = [{"feature_set": "Baseline PDF", "model": "LogReg (unweighted)", **base_lr_ov}]

    if has_enriched:
        enr_lr_ov, _, _ = evaluate_model_cv(
            df,
            lambda: build_logistic_pipeline(
                continuous_features=ENRICHED_LOGREG_CONTINUOUS_FEATURES,
                binary_features=ENRICHED_LOGREG_BINARY_FEATURES,
                categorical_features=ENRICHED_CATEGORICAL_FEATURES,
            ),
            n_splits=args.n_splits,
        )
        cv_rows.append({"feature_set": "Enriched 360 (VIF<3)", "model": "LogReg (unweighted)", **enr_lr_ov})

        # 2. Match-grouped hyperparameter tuning
        family = "xgb" if has_xgb else "hgb"
        print(f"=== Tuning Enriched {family.upper()} via Match-Grouped CV ===")
        board, best_hp, oof_best = tune_gbdt_grouped_cv(df, model_family=family, n_splits=args.n_splits)
        print(board[["config", "roc_auc", "pr_auc", "log_loss", "brier_score"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        board.to_csv(args.output_dir / f"tuning_leaderboard_{family}.csv", index=False)

        best_fac = (
            (lambda: build_xgb_pipeline(numeric_features=ENRICHED_TREE_NUMERIC_FEATURES, categorical_features=ENRICHED_CATEGORICAL_FEATURES, **best_hp))
            if family == "xgb"
            else (lambda: build_hgb_pipeline(numeric_features=ENRICHED_TREE_NUMERIC_FEATURES, categorical_features=ENRICHED_CATEGORICAL_FEATURES, **best_hp))
        )
        cv_rows.append({"feature_set": "Enriched 360", "model": f"Tuned {family.upper()} (unweighted)", **board.iloc[0].to_dict()})

        # 3. Post-hoc calibration (balanced uncal vs Platt vs Isotonic)
        print("\n=== Post-Hoc Calibration Check (Fixing Balanced Brier Penalty) ===")
        cal_rows = []
        bal_raw, _, _ = evaluate_model_cv(df, best_fac, n_splits=args.n_splits, balance_classes=True)
        cal_rows.append({"setting": f"Tuned {family.upper()} (balanced, uncalibrated)", **bal_raw})
        for method in ("sigmoid", "isotonic"):
            cal_ov, _, _ = evaluate_calibrated_model_cv(df, best_fac, method=method, n_splits=args.n_splits, balance_classes=True)
            cal_rows.append({"setting": f"Tuned {family.upper()} (balanced + {method})", **cal_ov})
        unw_iso, _, _ = evaluate_calibrated_model_cv(df, best_fac, method="isotonic", n_splits=args.n_splits, balance_classes=False)
        cal_rows.append({"setting": f"Tuned {family.upper()} (unweighted + isotonic)", **unw_iso})
        cal_df = pd.DataFrame(cal_rows)[["setting", "roc_auc", "pr_auc", "log_loss", "brier_score"]]
        print(cal_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        cal_df.to_csv(args.output_dir / "calibration_comparison.csv", index=False)

        # 4. VIF before vs after pruning + Odds Ratios
        print("\n=== Enriched LogReg VIF Audit (Legacy vs Pruned) ===")
        vif_old = compute_vif_table(df, ENRICHED_LOGREG_LEGACY_CONTINUOUS_FEATURES + ENRICHED_LOGREG_BINARY_FEATURES)
        vif_new = compute_vif_table(df, ENRICHED_LOGREG_CONTINUOUS_FEATURES + ENRICHED_LOGREG_BINARY_FEATURES)
        print(f"Max VIF before pruning: {vif_old['vif'].max():.2f} -> after pruning: {vif_new['vif'].max():.2f}")
        vif_new.to_csv(args.output_dir / "vif_pruned_enriched_logreg.csv", index=False)

        lr_enr = build_logistic_pipeline(
            continuous_features=ENRICHED_LOGREG_CONTINUOUS_FEATURES,
            binary_features=ENRICHED_LOGREG_BINARY_FEATURES,
            categorical_features=ENRICHED_CATEGORICAL_FEATURES,
        )
        lr_enr.fit(df, y)
        odds = extract_logistic_odds_ratios(lr_enr, X_fit=df)
        odds.to_csv(args.output_dir / "logreg_odds_ratios_vif_clean.csv", index=False)

        # 5. Conditional subgroups + late-game interaction test
        print("\n=== Conditional Subgroup Performance (Tuned OOF) ===")
        sub_df = evaluate_conditional_subgroups(df, oof_best)
        print(sub_df[["slice_group", "subgroup", "n_rows", "observed_rate_pct", "mean_pred_pct", "roc_auc"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        sub_df.to_csv(args.output_dir / "conditional_subgroups.csv", index=False)

        late_df = test_late_game_interaction_odds(df)
        print("\n=== Late-Game (>75') Interaction Odds Ratios ===")
        print(late_df[["feature", "odds_ratio", "or_ci_low", "or_ci_high", "p_value"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        late_df.to_csv(args.output_dir / "late_game_interaction_odds.csv", index=False)

        # 6. Top-k & decile lift
        print("\n=== Coach-Friendly Top-k Lift (Tuned Enriched vs Baseline LogReg) ===")
        topk_best = compute_topk_lift_metrics(y, oof_best)
        topk_base = compute_topk_lift_metrics(y, oof_base_lr)
        topk_best.insert(0, "model", f"Tuned Enriched {family.upper()}")
        topk_base.insert(0, "model", "Baseline LogReg")
        topk_all = pd.concat([topk_base, topk_best], ignore_index=True)
        print(topk_all.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        topk_all.to_csv(args.output_dir / "topk_lift_comparison.csv", index=False)

        dec_df = compute_decile_lift_table(y, oof_best)
        dec_df.to_csv(args.output_dir / "decile_lift_table.csv", index=False)

        # 7. LOTO & OOF permutation importance & case study selection
        loto_df = evaluate_model_loto(df, best_fac)
        loto_df.to_csv(args.output_dir / f"loto_tuned_{family}.csv", index=False)
        perm_df = compute_cv_permutation_importance(df, best_fac, n_splits=args.n_splits, n_repeats=5)
        perm_df.to_csv(args.output_dir / f"permutation_importance_tuned_{family}.csv", index=False)
        cases_df = select_case_studies(df, oof_best)
        cases_df.to_csv(args.output_dir / "selected_case_studies.csv", index=False)

    cv_df = pd.DataFrame(cv_rows)[["feature_set", "model", "roc_auc", "pr_auc", "log_loss", "brier_score"]]
    cv_df.to_csv(args.output_dir / "cv_results.csv", index=False)
    print(f"\nSaved all Final-Phase outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
