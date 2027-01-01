"""Generate BOTH self-contained, Kaggle-ready Jupyter notebooks from the verified src/ modules.

Running this script produces:
    1. notebooks/01_statsbomb_360_audit_and_pipeline.ipynb
       -> 166-match StatsBomb 360 audit, data-cleaning funnel, enriched leak-free 360 spatial &
          pre-event feature extraction, and dataset export (main, raw cd=0s, and 3x3 grid)
    2. notebooks/02_modeling_sensitivity_and_interpretation.ipynb  [FINAL PHASE]
       -> Runs directly on top of Notebook 01's already-saved Parquet output (NO re-downloading
          of 166 matches required!), covering:
            - Baseline PDF vs. Enriched 360 comparison (LogReg, HistGB, XGBoost)
            - Match-Grouped Hyperparameter Tuning (XGBoost & HistGB)
            - Post-Hoc Calibration (Platt/Sigmoid & Isotonic fixing balanced Brier penalty)
            - Leave-One-Tournament-Out (LOTO) robustness check across all models
            - VIF-Pruned Enriched LogReg (VIF < 3 before-vs-after audit + 95% CI Odds Ratios)
            - Out-of-Fold Permutation Importance & Out-of-Sample TreeSHAP
            - Conditional Match-Context Subgroups & Late-Game (>75') Interaction Test
            - Coach-Friendly Top-k Precision/Lift & 10-Decile Risk Gains Chart
            - 3 Real StatsBomb 360 Freeze-Frame Case Studies (mplsoccer + Local TreeSHAP)
            - mplsoccer Actual vs. Predicted vs. Residual Pitch Maps
            - Full 3x3 Radius x Time-Window Sensitivity Analysis
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
NB1_PATH = ROOT / "notebooks" / "01_statsbomb_360_audit_and_pipeline.ipynb"
NB2_PATH = ROOT / "notebooks" / "02_modeling_sensitivity_and_interpretation.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


def inline_src_module(filename: str) -> str:
    """Read a src/ module and strip relative imports so it runs cleanly inside a notebook."""
    raw = (SRC_DIR / filename).read_text(encoding="utf-8")
    cleaned_lines = []
    skip_paren = False
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("from __future__ import"):
            continue
        if stripped.startswith("from ."):
            if "(" in stripped and ")" not in stripped:
                skip_paren = True
            continue
        if skip_paren:
            if ")" in stripped:
                skip_paren = False
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def _wrap_nb(cells: list) -> Dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_notebook_01() -> dict:
    cells = [
        md_cell(
            """
# Notebook 01: StatsBomb 360 Data Audit & Clean Enriched Dataset Builder

**Team:** Varchester Penaited (CSE490D)  
**Project:** *Tackle or Hold? Predicting Defenders' Tackling Decisions from Freeze-Frame Data*

### Kaggle Quick-Start Instructions
1. Open Kaggle Notebooks -> **New Notebook** -> **File -> Import Notebook** and upload this file (`01_statsbomb_360_audit_and_pipeline.ipynb`).
2. In the right-hand **Settings** sidebar, toggle **Internet = ON** (required for `statsbombpy`, `mplsoccer`, and fetching StatsBomb Open Data from GitHub).
3. `MATCHES_PER_TOURNAMENT = None` is pre-configured to process **all 166 matches** (~10-15 min on Save & Run All; set to `3` if you want a 1-minute smoke test first).
4. Click **Save Version -> Save & Run All**, then attach this notebook's output to **Notebook 02** (`+ Add Input -> Your Work -> Notebook 01`) so every modeling, SHAP, and final-phase analysis run takes only ~2-3 minutes without re-downloading data!
"""
        ),
        code_cell(
            """
# Install StatsBomb and pitch visualization packages (required on Kaggle)
!pip install -q statsbombpy mplsoccer
"""
        ),
        code_cell(
            """
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import Pitch
from tqdm.auto import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# Run Configuration (None = ALL 166 matches; set to 3 for a 1-min quick test)
# ============================================================
MATCHES_PER_TOURNAMENT = None       # All 166 matches across Euro 2020, WC 2022, Euro 2024
COOLDOWN_SECONDS = 2.0              # Per-(period, possession, carrier) cooldown to prevent duplicate tackles
DEDUP_SAME_TIMESTAMP = True         # Collapse simultaneous Ball Receipt* + Carry pairs
DROP_FLIPPED_FRAMES = True          # Drop corrupted inverted 360 frames (where teammate polarity is inverted)
EXCLUDE_SIMULTANEOUS_TACKLES = True # Exclude dt == 0.0 contact frames so every label=1 is strictly future (0 < dt <= window)
BUILD_SENSITIVITY_GRID = True       # Saves all 9 (3x3 radius x window) Parquet files for Notebook 02
RANDOM_STATE = 42

IS_KAGGLE = Path("/kaggle/working").exists()
DATA_DIR = Path("/kaggle/working/data_cache") if IS_KAGGLE else Path("data")
PROCESSED_DIR = Path("/kaggle/working/processed") if IS_KAGGLE else Path("data/processed")
OUT_DIR = Path("/kaggle/working/outputs/audit") if IS_KAGGLE else Path("outputs/audit")

DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Environment:   {'Kaggle' if IS_KAGGLE else 'Local'}")
print(f"Raw cache dir: {DATA_DIR}")
print(f"Processed dir: {PROCESSED_DIR}")
print(f"Audit out dir: {OUT_DIR}")
"""
        ),
        md_cell(
            """
## 1. Self-Contained Data & Enriched Feature Pipeline Modules
"""
        ),
        code_cell(inline_src_module("config.py")),
        code_cell(inline_src_module("data_loader.py")),
        code_cell(inline_src_module("features.py")),
        code_cell(inline_src_module("audit.py")),
        md_cell(
            """
## 2. Fetch 166-Match Catalog & Run Full StatsBomb 360 Audit
"""
        ),
        code_cell(
            """
catalog = get_match_catalog(cache_dir=DATA_DIR)
cat_summary = (
    catalog.groupby(["tournament_slug", "tournament_name", "competition_id", "season_id"])
    .size()
    .reset_index(name="n_matches")
)
display(cat_summary)
print(f"Total matches in catalog: {len(catalog)}")
"""
        ),
        code_cell(
            """
extract_cfg = ExtractionConfig(
    defender_radius_m=DEFAULT_DEFENDER_RADIUS_M,
    tackle_window_s=DEFAULT_TACKLE_WINDOW_S,
    dedup_same_timestamp=DEDUP_SAME_TIMESTAMP,
    cooldown_s=COOLDOWN_SECONDS,
    drop_flipped_frames=DROP_FLIPPED_FRAMES,
    exclude_simultaneous_tackles=EXCLUDE_SIMULTANEOUS_TACKLES,
)
sens_dir = (PROCESSED_DIR / "sensitivity") if BUILD_SENSITIVITY_GRID else None

audit = audit_match_subset(
    catalog=catalog,
    matches_per_tournament=MATCHES_PER_TOURNAMENT,
    cache_dir=DATA_DIR,
    random_state=RANDOM_STATE,
    extraction_config=extract_cfg,
    run_sensitivity=BUILD_SENSITIVITY_GRID,
    save_sensitivity_dir=sens_dir,
)

ms = audit["match_summary"]
cov = audit["event_coverage"]
cleaning = audit["cleaning_diagnostics"]
leak_diag = audit["leakage_diagnostics"]
dp_main = audit["decision_points"]
dp_raw = audit["decision_points_raw"]
sens = audit["sensitivity_grid"]

print(f"Matches audited: {len(ms)} | With 360 frames: {int(ms['has_360'].sum())}/{len(ms)}")
display(
    ms.groupby("tournament_slug")[
        [
            "n_tackles",
            "n_dp_raw",
            "n_pos_raw",
            "n_unique_tackles_raw",
            "n_decision_points",
            "n_positive_labels",
            "n_unique_tackles_matched",
        ]
    ].sum()
)

print("\\nData-Cleaning Funnel (Exact Counts Filtered):")
print(json.dumps(cleaning, indent=2))

print("\\nEvent-Type 360 Freeze-Frame Coverage:")
display(cov)

print("\\nDuel Types Breakdown:")
display(audit["duel_types"].to_frame("count"))

print("\\nRaw Actor Alignment (before dropping corrupted flipped frames):")
print(json.dumps(audit["actor_alignment"], indent=2))
"""
        ),
        md_cell(
            """
## 3. Post-Cleaning Verification & Deduplication Diagnostics
"""
        ),
        code_cell(
            """
overlap = audit["overlap_summary"]
tot_bc = overlap["n_bc_360"].sum()
print(f"Rapid consecutive ball-carrier 360 events (same possession, total={tot_bc:,}):")
for col in ["same_ts", "within_1s", "within_2s", "within_3s"]:
    c = int(overlap[col].sum())
    print(f"  {col:10s}: {c:,} ({100.0 * c / max(1, tot_bc):.1f}%)")

n_pos_raw = int(dp_raw["label"].sum())
n_uniq_raw = int(dp_raw.loc[dp_raw["label"] == 1, ["match_id", "matched_tackle_index"]].drop_duplicates().shape[0])
n_pos_main = int(dp_main["label"].sum())
n_uniq_main = int(dp_main.loc[dp_main["label"] == 1, ["match_id", "matched_tackle_index"]].drop_duplicates().shape[0])

dedup_cmp = pd.DataFrame(
    [
        {
            "dataset": "Raw pre-decision (no dedup, cd=0s)",
            "n_rows": len(dp_raw),
            "n_positive_rows": n_pos_raw,
            "n_unique_tackles": n_uniq_raw,
            "duplication_ratio": n_pos_raw / max(1, n_uniq_raw),
            "tackle_rate_pct": 100.0 * dp_raw["label"].mean(),
        },
        {
            "dataset": f"Clean pre-decision (same-ts dedup, cd={COOLDOWN_SECONDS:g}s)",
            "n_rows": len(dp_main),
            "n_positive_rows": n_pos_main,
            "n_unique_tackles": n_uniq_main,
            "duplication_ratio": n_pos_main / max(1, n_uniq_main),
            "tackle_rate_pct": 100.0 * dp_main["label"].mean(),
        },
    ]
)
print("\\nDeduplication Comparison:")
display(dedup_cmp)

print("\\nPost-Cleaning Event-Type & dt==0.0 Verification (should show 0 flipped frames & 0 dt==0):")
display(leak_diag)

print("\\nSensitivity Grid Summary (3x3 Radius x Time Window):")
display(sens)
"""
        ),
        md_cell(
            """
## 4. Export Clean Enriched Datasets & Audit Tables for Notebook 02
"""
        ),
        code_cell(
            """
main_path = PROCESSED_DIR / f"decision_points_main_r5m_w3s_cd{COOLDOWN_SECONDS:g}s.parquet"
raw_path = PROCESSED_DIR / "decision_points_raw_r5m_w3s_cd0s.parquet"

dp_main.to_parquet(main_path, index=False)
dp_raw.to_parquet(raw_path, index=False)

cat_summary.to_csv(OUT_DIR / "catalog_summary.csv", index=False)
ms.to_csv(OUT_DIR / "match_summary.csv", index=False)
cov.to_csv(OUT_DIR / "event_coverage.csv", index=False)
dedup_cmp.to_csv(OUT_DIR / "dedup_comparison.csv", index=False)
if not leak_diag.empty:
    leak_diag.to_csv(OUT_DIR / "leakage_diagnostics.csv", index=False)
if not sens.empty:
    sens.to_csv(OUT_DIR / "sensitivity_grid.csv", index=False)
with open(OUT_DIR / "actor_alignment.json", "w", encoding="utf-8") as f:
    json.dump(audit["actor_alignment"], f, indent=2)
with open(OUT_DIR / "cleaning_diagnostics.json", "w", encoding="utf-8") as f:
    json.dump(cleaning, f, indent=2)

print(f"Saved main dataset: {main_path} ({len(dp_main):,} rows, {dp_main.shape[1]} columns)")
print(f"Saved raw dataset:  {raw_path} ({len(dp_raw):,} rows)")
if sens_dir is not None and sens_dir.exists():
    sens_files = sorted(sens_dir.glob("*.parquet"))
    print(f"Saved {len(sens_files)} sensitivity Parquet files in {sens_dir}")
"""
        ),
        md_cell(
            """
## 5. Visual Audit: Clean Pitch Map & Smooth Defender Distance Distribution
"""
        ),
        code_cell(
            """
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

pitch = Pitch(pitch_type="statsbomb", line_color="#222222", pitch_color="#f7f7f7")
pitch.draw(ax=axes[0])
bs_all = pitch.bin_statistic(dp_main["carrier_x_yd"], dp_main["carrier_y_yd"], statistic="count", bins=(6, 4))
bs_rate = pitch.bin_statistic(
    dp_main["carrier_x_yd"], dp_main["carrier_y_yd"], values=dp_main["label"], statistic="mean", bins=(6, 4)
)
bs_rate["statistic"] = np.where(bs_all["statistic"] >= 10, bs_rate["statistic"] * 100.0, np.nan)
hm = pitch.heatmap(bs_rate, ax=axes[0], cmap="YlOrRd", edgecolors="#cccccc", alpha=0.85)
pitch.label_heatmap(bs_rate, color="#111111", fontsize=9, ax=axes[0], ha="center", va="center", str_format="{:.1f}%")
cbar = fig.colorbar(hm, ax=axes[0], fraction=0.035, pad=0.02)
cbar.set_label("Tackle Rate (%)")
axes[0].set_title("Clean Pre-Decision Tackle Rate by Pitch Zone (Attacks Left -> Right)")

axes[1].hist(dp_main.loc[dp_main["label"] == 0, "defender_dist_m"], bins=25, density=True, alpha=0.6, label="Hold (0)")
axes[1].hist(dp_main.loc[dp_main["label"] == 1, "defender_dist_m"], bins=25, density=True, alpha=0.6, label="Future Tackle (1)")
axes[1].set_xlabel("Nearest Defender Distance to Ball Carrier (m)")
axes[1].set_ylabel("Density")
axes[1].set_title("Nearest Defender Distance (Artifact-Free Pre-Decision)")
axes[1].legend()

plt.tight_layout()
plt.savefig(OUT_DIR / "audit_spatial_overview.png", dpi=150, bbox_inches="tight")
plt.show()
"""
        ),
    ]
    return _wrap_nb(cells)


def build_notebook_02() -> dict:
    cells = [
        md_cell(
            """
# Notebook 02 (Final Phase): Modeling, Tuning, Recalibration, Lift, Subgroups & 360 Case Studies

**Team:** Varchester Penaited (CSE490D)  
**Project:** *Tackle or Hold? Predicting Defenders' Tackling Decisions from Freeze-Frame Data*

### Runs Directly on Your Already-Saved Notebook 01 v2 Output (NO 166-Match Re-Download!)
Implements **all 5 Final-Phase Future Work deliverables** alongside the full benchmark suite:
1. **VIF-Pruned Enriched Logistic Regression (`VIF < 3`):** Prunes redundant goal-side collinearity (`VIF 10.4 -> < 3`) and verifies SHAP-consistent Odds Ratios (with 95% Wald CIs).
2. **Match-Grouped Hyperparameter Tuning + Post-Hoc Calibration:** Tunes `XGBoost` and `HistGB` strictly on unseen matches and evaluates **Platt (sigmoid)** & **Isotonic** recalibration to fix balanced class-weighting's Brier penalty (`0.186 -> ~0.058`).
3. **Conditional Match-Context Subgroups & Late-Game (`>75'`) Interaction Test:** Evaluates performance and tactical tackle shifts across late-game trailing/leading, counter-attacks vs. settled play, penalty box vs. wide channels, and defensive cover states.
4. **Coach-Friendly Decision Metrics (Top-k Lift & 10-Decile Risk Gains Chart):** Translates PR-AUC into concrete **Precision@Top-5%/10%/20%** and **Decile Lift** comparisons against the Baseline LogReg.
5. **3 Real StatsBomb 360 Freeze-Frame Case Studies (`mplsoccer` + Local TreeSHAP):** Visualizes a held-out **True Positive**, **Tactical Hold (True Negative)**, and **False Positive error case** with local feature attributions.

### Kaggle Quick-Start Instructions
1. Attach your existing **Notebook 01 v2** output (`+ Add Input -> Your Work -> 01-statsbomb-360-audit-and-pipeline-v2`).
2. Toggle **Internet = ON** (for `pip install mplsoccer statsbombpy`).
3. Click **Save Version -> Save & Run All** (~2-3 minutes on all 166 matches!). All CSV tables & figures are saved to `/kaggle/working/outputs/modeling/`.
"""
        ),
        code_cell(
            """
# Install mplsoccer & statsbombpy (statsbombpy is only used as fallback for the 3 case-study matches if raw frames aren't cached)
!pip install -q mplsoccer statsbombpy xgboost shap
"""
        ),
        code_cell(
            """
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from mplsoccer import Pitch
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay

warnings.filterwarnings("ignore")

IS_KAGGLE = Path("/kaggle/working").exists()
OUT_DIR = Path("/kaggle/working/outputs/modeling") if IS_KAGGLE else Path("outputs/modeling")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_CV_SPLITS = 5
RANDOM_STATE = 42
SHAP_MAX_ROWS = 3000


def discover_datasets():
    \"\"\"Auto-discover main, raw, sensitivity Parquet files, and optional raw 360 frames cache.\"\"\"
    search_roots = [
        Path("/kaggle/input"),
        Path("/kaggle/working/processed"),
        Path("/kaggle/working/data_cache"),
        Path("data"),
    ]
    main_path = None
    raw_path = None
    sens_files = []
    frames_dir = None

    for root in search_roots:
        if not root.exists():
            continue
        if main_path is None:
            hits = sorted(root.rglob("decision_points_main_*.parquet"))
            if hits:
                main_path = hits[0]
        if raw_path is None:
            hits = sorted(root.rglob("decision_points_raw_*.parquet"))
            if hits:
                raw_path = hits[0]
        if not sens_files:
            hits = sorted(root.rglob("sensitivity/decision_points_r*.parquet"))
            if hits:
                sens_files = hits
        if frames_dir is None:
            f_hits = sorted(root.rglob("frames/*.parquet"))
            if f_hits:
                frames_dir = f_hits[0].parent

    if main_path is None:
        for root in search_roots:
            if not root.exists():
                continue
            hits = sorted(root.rglob("*.parquet"))
            if hits:
                main_path = hits[0]
                break

    if main_path is None:
        raise FileNotFoundError(
            "Could not find any decision-point Parquet file. "
            "On Kaggle, click '+ Add Input -> Your Work' and attach Notebook 01 v2's saved output."
        )
    return main_path, raw_path, sens_files, frames_dir


MAIN_PATH, RAW_PATH, SENS_FILES, FRAMES_DIR = discover_datasets()
print(f"Main dataset:      {MAIN_PATH}")
print(f"Raw reference:     {RAW_PATH}")
print(f"Sensitivity files: {len(SENS_FILES)}")
print(f"Raw frames cache:  {FRAMES_DIR}")
print(f"Outputs directory: {OUT_DIR}")
"""
        ),
        md_cell(
            """
## 1. Self-Contained Validation & Final-Phase Modeling Modules
"""
        ),
        code_cell(inline_src_module("config.py")),
        code_cell(inline_src_module("validation.py")),
        code_cell(inline_src_module("modeling.py")),
        md_cell(
            """
## 2. Load Clean 166-Match Pre-Decision Dataset & Verify Zero Artifacts
"""
        ),
        code_cell(
            """
df = pd.read_parquet(MAIN_PATH)
y_true = df["label"].to_numpy(dtype=int)
n_matches = df["match_id"].nunique()
n_splits = max(2, min(N_CV_SPLITS, n_matches))

print(f"Rows: {len(df):,} | Matches: {n_matches} | Tournaments: {df['tournament_slug'].nunique()}")
print(f"Positives (strictly future tackle=1): {int(y_true.sum()):,} ({100.0 * y_true.mean():.2f}%)")
if "matched_tackle_index" in df.columns:
    n_uniq = int(df.loc[df["label"] == 1, ["match_id", "matched_tackle_index"]].drop_duplicates().shape[0])
    print(f"Unique tackles matched: {n_uniq:,} (duplication ratio: {y_true.sum() / max(1, n_uniq):.2f}x)")
if "frame_was_flipped" in df.columns:
    print(f"Flipped frames remaining: {int(df['frame_was_flipped'].sum())} (expected: 0)")
if "time_to_tackle_s" in df.columns:
    print(f"Simultaneous dt==0.0 positives remaining: {int((df['time_to_tackle_s'] == 0.0).sum())} (expected: 0)")

has_enriched = all(
    c in df.columns for c in ENRICHED_TREE_NUMERIC_FEATURES + ENRICHED_CATEGORICAL_FEATURES
)
if not has_enriched:
    missing_cols = [c for c in ENRICHED_TREE_NUMERIC_FEATURES + ENRICHED_CATEGORICAL_FEATURES if c not in df.columns]
    raise RuntimeError(f"Dataset is missing enriched columns: {missing_cols}. Attach Notebook 01 v2 output!")

display(
    df.groupby("tournament_slug").agg(
        matches=("match_id", "nunique"),
        rows=("label", "count"),
        positives=("label", "sum"),
        tackle_rate_pct=("label", lambda s: 100.0 * s.mean()),
    ).round(2)
)
"""
        ),
        md_cell(
            """
## 3. Baseline PDF vs. Enriched 360 Comparison (5-Fold Match-Grouped CV)
"""
        ),
        code_cell(
            """
def make_enriched_logreg():
    # Uses the new VIF-pruned Enriched LogReg feature set (max VIF < 3)
    return build_logistic_pipeline(
        continuous_features=ENRICHED_LOGREG_CONTINUOUS_FEATURES,
        binary_features=ENRICHED_LOGREG_BINARY_FEATURES,
        categorical_features=ENRICHED_CATEGORICAL_FEATURES,
    )


def make_enriched_hgb(**overrides):
    return build_hgb_pipeline(
        numeric_features=ENRICHED_TREE_NUMERIC_FEATURES,
        categorical_features=ENRICHED_CATEGORICAL_FEATURES,
        random_state=RANDOM_STATE,
        **overrides,
    )


def make_enriched_xgb(**overrides):
    return build_xgb_pipeline(
        numeric_features=ENRICHED_TREE_NUMERIC_FEATURES,
        categorical_features=ENRICHED_CATEGORICAL_FEATURES,
        random_state=RANDOM_STATE,
        **overrides,
    )


model_specs = [
    ("Baseline PDF", "LogReg (unweighted)", lambda: build_logistic_pipeline(), False),
    ("Baseline PDF", "HistGB (unweighted)", lambda: build_hgb_pipeline(random_state=RANDOM_STATE), False),
    ("Baseline PDF", "XGBoost (unweighted)", lambda: build_xgb_pipeline(random_state=RANDOM_STATE), False),
    ("Enriched 360", "LogReg VIF-clean (unweighted)", make_enriched_logreg, False),
    ("Enriched 360", "HistGB default (unweighted)", make_enriched_hgb, False),
    ("Enriched 360", "XGBoost default (unweighted)", make_enriched_xgb, False),
]

cv_rows = []
oof_store = {}
for tier, name, factory, bal in model_specs:
    overall, fold_df, oof = evaluate_model_cv(
        df, factory, n_splits=n_splits, balance_classes=bal
    )
    label_key = f"{tier} | {name}"
    overall["feature_set"] = tier
    overall["model"] = name
    overall["roc_auc_fold_std"] = float(fold_df["roc_auc"].std())
    overall["pr_auc_fold_std"] = float(fold_df["pr_auc"].std())
    cv_rows.append(overall)
    oof_store[label_key] = oof

cv_df = pd.DataFrame(cv_rows)[
    ["feature_set", "model", "roc_auc", "roc_auc_fold_std", "pr_auc", "pr_auc_fold_std", "log_loss", "brier_score"]
]
cv_df.to_csv(OUT_DIR / "cv_model_comparison.csv", index=False)
print(f"Match-Grouped {n_splits}-Fold CV Results (Baseline vs. Enriched 360):")
display(cv_df.round(4))
"""
        ),
        md_cell(
            """
## 4. Final-Phase Deliverable A: Match-Grouped Hyperparameter Tuning & Post-Hoc Recalibration

1. **Disciplined Match-Grouped Tuning:** Evaluates regularized depth/leaf/shrinkage configs for both **XGBoost** and **HistGB** strictly across 5-fold match-grouped CV (selecting by lowest unseen-match Log Loss).
2. **Post-Hoc Calibration (Platt & Isotonic):** Fits calibrators strictly on an **inner match-grouped calibration split** inside each outer fold (zero leakage!) to verify whether recalibration fixes the Brier penalty (`0.186 -> ~0.058`) of balanced class weighting.
"""
        ),
        code_cell(
            """
# 4A. Match-grouped hyperparameter tuning for XGBoost and HistGB
xgb_board, best_xgb_hp, oof_tuned_xgb = tune_gbdt_grouped_cv(
    df, model_family="xgb", n_splits=n_splits, random_state=RANDOM_STATE
)
hgb_board, best_hgb_hp, oof_tuned_hgb = tune_gbdt_grouped_cv(
    df, model_family="hgb", n_splits=n_splits, random_state=RANDOM_STATE
)

xgb_board.to_csv(OUT_DIR / "tuning_leaderboard_xgb.csv", index=False)
hgb_board.to_csv(OUT_DIR / "tuning_leaderboard_hgb.csv", index=False)

print("=== XGBoost Match-Grouped Tuning Leaderboard (sorted by Log Loss) ===")
display(xgb_board[["config", "roc_auc", "roc_auc_std", "pr_auc", "log_loss", "brier_score"]].round(4))
print("Best XGBoost params:", best_xgb_hp)

print("\\n=== HistGB Match-Grouped Tuning Leaderboard (sorted by Log Loss) ===")
display(hgb_board[["config", "roc_auc", "roc_auc_std", "pr_auc", "log_loss", "brier_score"]].round(4))
print("Best HistGB params:", best_hgb_hp)

make_tuned_xgb = lambda: make_enriched_xgb(**best_xgb_hp)
make_tuned_hgb = lambda: make_enriched_hgb(**best_hgb_hp)
oof_store["Enriched 360 | Tuned XGBoost"] = oof_tuned_xgb
oof_store["Enriched 360 | Tuned HistGB"] = oof_tuned_hgb
"""
        ),
        code_cell(
            """
# 4B. Post-hoc calibration check (fixing balanced class weighting's Brier penalty)
cal_specs = [
    ("Tuned XGBoost (unweighted, raw)", make_tuned_xgb, False, None),
    ("Tuned XGBoost (balanced, uncalibrated)", make_tuned_xgb, True, None),
    ("Tuned XGBoost (balanced + Platt/Sigmoid)", make_tuned_xgb, True, "sigmoid"),
    ("Tuned XGBoost (balanced + Isotonic)", make_tuned_xgb, True, "isotonic"),
    ("Tuned XGBoost (unweighted + Isotonic)", make_tuned_xgb, False, "isotonic"),
]

cal_rows = []
cal_oof = {}
for label, fac, bal, method in cal_specs:
    if method is None:
        ov, _, oof = evaluate_model_cv(df, fac, n_splits=n_splits, balance_classes=bal)
    else:
        ov, _, oof = evaluate_calibrated_model_cv(
            df, fac, method=method, n_splits=n_splits, balance_classes=bal, random_state=RANDOM_STATE
        )
    cal_rows.append({"setting": label, **ov})
    cal_oof[label] = oof

cal_df = pd.DataFrame(cal_rows)[["setting", "roc_auc", "pr_auc", "log_loss", "brier_score"]]
cal_df.to_csv(OUT_DIR / "calibration_recalibration_comparison.csv", index=False)
print("=== Post-Hoc Recalibration Comparison (Match-Grouped OOF) ===")
display(cal_df.round(4))

# 3-panel figure: Calibration (showing Platt/Isotonic rescue!), ROC, and PR curves
fig, axes = plt.subplots(1, 3, figsize=(18, 5.3))

for name in [
    "Tuned XGBoost (unweighted, raw)",
    "Tuned XGBoost (balanced, uncalibrated)",
    "Tuned XGBoost (balanced + Platt/Sigmoid)",
    "Tuned XGBoost (balanced + Isotonic)",
]:
    CalibrationDisplay.from_predictions(
        y_true, cal_oof[name], n_bins=10, strategy="quantile", name=name.replace("Tuned XGBoost ", ""), ax=axes[0]
    )
axes[0].set_title("Recalibration Fixes Balanced Brier Penalty")
axes[0].legend(fontsize=8)

curve_items = [
    ("Baseline LogReg", oof_store["Baseline PDF | LogReg (unweighted)"]),
    ("Baseline XGBoost", oof_store["Baseline PDF | XGBoost (unweighted)"]),
    ("Enriched LogReg (VIF<3)", oof_store["Enriched 360 | LogReg VIF-clean (unweighted)"]),
    ("Tuned HistGB", oof_tuned_hgb),
    ("Tuned XGBoost", oof_tuned_xgb),
]
for label, probs in curve_items:
    RocCurveDisplay.from_predictions(y_true, probs, name=label, ax=axes[1])
axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
axes[1].set_title("Out-of-Fold ROC Curves (Final Phase)")

for label, probs in curve_items:
    PrecisionRecallDisplay.from_predictions(y_true, probs, name=label, ax=axes[2])
axes[2].axhline(y_true.mean(), color="k", linestyle="--", alpha=0.4, label=f"Base rate ({y_true.mean():.3f})")
axes[2].legend(loc="upper right", fontsize=8)
axes[2].set_title("Out-of-Fold Precision-Recall Curves")

plt.tight_layout()
plt.savefig(OUT_DIR / "calibration_roc_pr_curves.png", dpi=150, bbox_inches="tight")
plt.show()
"""
        ),
        md_cell(
            """
## 5. Leave-One-Tournament-Out (LOTO) Robustness Check (Baseline vs. Tuned Models)
"""
        ),
        code_cell(
            """
loto_specs = [
    ("Baseline PDF", "LogReg", lambda: build_logistic_pipeline()),
    ("Baseline PDF", "XGBoost", lambda: build_xgb_pipeline(random_state=RANDOM_STATE)),
    ("Enriched 360", "LogReg (VIF<3)", make_enriched_logreg),
    ("Enriched 360", "Tuned HistGB", make_tuned_hgb),
    ("Enriched 360", "Tuned XGBoost", make_tuned_xgb),
]

loto_parts = []
for tier, m_name, fac in loto_specs:
    ldf = evaluate_model_loto(df, fac)
    ldf.insert(0, "model", m_name)
    ldf.insert(0, "feature_set", tier)
    loto_parts.append(ldf)

loto_df = pd.concat(loto_parts, ignore_index=True)
loto_df.to_csv(OUT_DIR / "loto_results.csv", index=False)
display(
    loto_df[
        ["feature_set", "model", "held_out_tournament", "roc_auc", "pr_auc", "log_loss", "brier_score"]
    ].round(4)
)

print("\\nLOTO Mean Across Held-Out Tournaments:")
display(
    loto_df.groupby(["feature_set", "model"])[["roc_auc", "pr_auc", "log_loss", "brier_score"]]
    .mean()
    .round(4)
)
"""
        ),
        md_cell(
            """
## 6. Final-Phase Deliverable B: VIF-Pruned Odds Ratios (`VIF < 3`), Permutation Importance & TreeSHAP

Explicitly verifies the **before-vs-after VIF fix** (pruning redundant `defender_goal_angle_cos` & `goal_dist_diff_m` from Enriched LogReg drops max VIF from `10.43` to `< 3.0` and restores a clean, SHAP-consistent `is_goal_side` odds ratio!).
"""
        ),
        code_cell(
            """
# 6A. Before-vs-After VIF Audit + Clean Enriched Logistic Regression Odds Ratios (95% CIs)
vif_before = compute_vif_table(
    df, numeric_cols=ENRICHED_LOGREG_LEGACY_CONTINUOUS_FEATURES + ENRICHED_LOGREG_BINARY_FEATURES
)
vif_after = compute_vif_table(
    df, numeric_cols=ENRICHED_LOGREG_CONTINUOUS_FEATURES + ENRICHED_LOGREG_BINARY_FEATURES
)
vif_after.to_csv(OUT_DIR / "vif_pruned_enriched_logreg.csv", index=False)

print(f"Enriched LogReg Max VIF BEFORE pruning: {vif_before['vif'].max():.2f} (top: {vif_before.iloc[0]['feature']})")
print(f"Enriched LogReg Max VIF AFTER pruning:  {vif_after['vif'].max():.2f} (target: < 3.00)")
display(vif_after.round(2))

# Verify AUC didn't suffer while fixing collinearity
ov_legacy, _, _ = evaluate_model_cv(
    df,
    lambda: build_logistic_pipeline(
        continuous_features=ENRICHED_LOGREG_LEGACY_CONTINUOUS_FEATURES,
        binary_features=ENRICHED_LOGREG_BINARY_FEATURES,
        categorical_features=ENRICHED_CATEGORICAL_FEATURES,
    ),
    n_splits=n_splits,
)
ov_pruned, _, _ = evaluate_model_cv(df, make_enriched_logreg, n_splits=n_splits)
print(
    f"Enriched LogReg ROC-AUC: before={ov_legacy['roc_auc']:.4f} vs after pruning={ov_pruned['roc_auc']:.4f} "
    f"(PR-AUC: {ov_legacy['pr_auc']:.4f} vs {ov_pruned['pr_auc']:.4f})"
)

lr_enr = make_enriched_logreg()
lr_enr.fit(df, y_true)
odds_enr = extract_logistic_odds_ratios(lr_enr, X_fit=df)
odds_enr.to_csv(OUT_DIR / "logreg_odds_ratios_vif_clean.csv", index=False)
print("\\nVIF-Clean Enriched Logistic Regression Odds Ratios (note clean is_goal_side OR < 1!):")
display(odds_enr.round(4))

plot_or = odds_enr.sort_values("odds_ratio", ascending=True).copy()
clean_labels = [
    f"{f.replace('num__', '').replace('bin__', '').replace('cat__', '')} ({u})"
    for f, u in zip(plot_or["feature"], plot_or["unit"])
]
fig, ax = plt.subplots(figsize=(10, max(6.8, 0.34 * len(plot_or))))
y_pos = np.arange(len(plot_or))
ax.errorbar(
    plot_or["odds_ratio"],
    y_pos,
    xerr=[
        plot_or["odds_ratio"] - plot_or["or_ci_low"],
        plot_or["or_ci_high"] - plot_or["odds_ratio"],
    ],
    fmt="o",
    color="#006f94",
    ecolor="#666666",
    capsize=3,
)
ax.axvline(1.0, color="#c2500c", linestyle="--", linewidth=1.3)
ax.set_yticks(y_pos)
ax.set_yticklabels(clean_labels, fontsize=8.5)
ax.set_xlabel("Odds Ratio (95% CI) — > 1 increases future tackle likelihood")
ax.set_title(f"VIF-Clean Enriched 360 Logistic Regression Odds Ratios (Max VIF = {vif_after['vif'].max():.2f})")
plt.tight_layout()
plt.savefig(OUT_DIR / "logreg_odds_ratios_vif_clean_forest.png", dpi=150, bbox_inches="tight")
plt.show()
"""
        ),
        code_cell(
            """
# 6B. Out-of-Fold Permutation Importance (Tuned Enriched XGBoost)
perm_pr = compute_cv_permutation_importance(
    df, make_tuned_xgb, n_splits=n_splits, scoring="average_precision", n_repeats=5, random_state=RANDOM_STATE
)
perm_roc = compute_cv_permutation_importance(
    df, make_tuned_xgb, n_splits=n_splits, scoring="roc_auc", n_repeats=5, random_state=RANDOM_STATE
)
perm_merged = perm_pr.merge(perm_roc, on="feature", suffixes=("_pr_auc", "_roc_auc"))
perm_merged.to_csv(OUT_DIR / "permutation_importance_tuned_xgb.csv", index=False)
display(perm_merged.head(15).round(5))

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for ax, col_m, col_s, title in [
    (axes[0], "importance_mean_pr_auc", "importance_std_pr_auc", "OOF Permutation Importance (PR-AUC Drop)"),
    (axes[1], "importance_mean_roc_auc", "importance_std_roc_auc", "OOF Permutation Importance (ROC-AUC Drop)"),
]:
    p_top = perm_merged.sort_values(col_m, ascending=False).head(15).sort_values(col_m, ascending=True)
    ax.barh(p_top["feature"], p_top[col_m], xerr=p_top[col_s], color="#006f94", alpha=0.88, capsize=3)
    ax.axvline(0.0, color="#333333", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Mean Metric Drop (across 5 match-grouped CV folds)")
plt.tight_layout()
plt.savefig(OUT_DIR / "permutation_importance_tuned_xgb.png", dpi=150, bbox_inches="tight")
plt.show()
"""
        ),
        code_cell(
            """
# 6C. Out-of-Sample TreeSHAP on Held-Out Fold 0 (Tuned Enriched XGBoost)
_, tr_idx_0, va_idx_0 = next(iter_match_grouped_cv(df, n_splits=n_splits))
xgb_fold0 = make_tuned_xgb()
xgb_fold0.fit(df.iloc[tr_idx_0], y_true[tr_idx_0])

shap_res = compute_tree_shap_importance(
    xgb_fold0, df.iloc[va_idx_0], max_rows=SHAP_MAX_ROWS, random_state=RANDOM_STATE
)
shap_grouped = shap_res["grouped_importance"]
shap_grouped.to_csv(OUT_DIR / "shap_grouped_importance_tuned.csv", index=False)
print("Top 15 Grouped Mean(|SHAP|) Importance (Held-Out Matches):")
display(shap_grouped.head(15).round(4))

plt.figure(figsize=(10, 6.5))
shap.summary_plot(shap_res["shap_values"], shap_res["X_transformed"], max_display=16, show=False)
plt.title("Tuned Enriched XGBoost TreeSHAP Summary (Held-Out Matches)")
plt.tight_layout()
plt.savefig(OUT_DIR / "shap_beeswarm_tuned_xgb.png", dpi=150, bbox_inches="tight")
plt.show()

dep_feats = [
    ("defender_dist_m", "defender_goal_angle_cos"),
    ("dist_to_touchline_m", "defender_touchline_trap"),
    ("defender_goal_angle_cos", "defender_dist_m"),
    ("second_defender_dist_m", "defender_dist_m"),
]
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, (feat, inter) in zip(axes.ravel(), dep_feats):
    if feat in shap_res["X_transformed"].columns:
        inter_col = inter if inter in shap_res["X_transformed"].columns else "auto"
        shap.dependence_plot(
            feat, shap_res["shap_values"], shap_res["X_transformed"],
            interaction_index=inter_col, ax=ax, show=False,
        )
        ax.set_title(f"SHAP Dependence: {feat}")
plt.tight_layout()
plt.savefig(OUT_DIR / "shap_dependence_spatial.png", dpi=150, bbox_inches="tight")
plt.show()
"""
        ),
        md_cell(
            """
## 7. Final-Phase Deliverable C: Conditional Match-Context Subgroups & Late-Game (`>75'`) Interaction Test

Tests whether game state (trailing vs. leading after minute 75) or tactical phase (counters vs. settled play, box vs. wide channels, cover vs. isolated) reveals conditional tackle shifts hidden in overall linear averages.
"""
        ),
        code_cell(
            """
sub_df = evaluate_conditional_subgroups(df, oof_tuned_xgb)
sub_df.to_csv(OUT_DIR / "conditional_subgroups.csv", index=False)
print("=== Conditional Tactical Subgroups (Tuned Enriched XGBoost OOF) ===")
display(sub_df.round(3))

late_or_df = test_late_game_interaction_odds(df)
late_or_df.to_csv(OUT_DIR / "late_game_interaction_odds.csv", index=False)
print("\\n=== Late-Game (>75') Interaction Odds Ratios (Controlling for All Spatial Features) ===")
display(late_or_df[["feature", "unit", "odds_ratio", "or_ci_low", "or_ci_high", "p_value"]].round(4))

# 2-panel visualization: Observed vs Predicted Tackle Rate & ROC-AUC by Subgroup
fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), sharey=True)
y_idx = np.arange(len(sub_df))
bar_h = 0.36

axes[0].barh(y_idx + bar_h / 2, sub_df["observed_rate_pct"], height=bar_h, color="#c2500c", alpha=0.88, label="Observed Tackle Rate (%)")
axes[0].barh(y_idx - bar_h / 2, sub_df["mean_pred_pct"], height=bar_h, color="#006f94", alpha=0.85, label="Predicted Mean Prob (%)")
axes[0].set_yticks(y_idx)
axes[0].set_yticklabels([f"[{g}] {s}" for g, s in zip(sub_df["slice_group"], sub_df["subgroup"])], fontsize=9)
axes[0].invert_yaxis()
axes[0].set_xlabel("Tackle Rate / Predicted Probability (%)")
axes[0].set_title("Subgroup Calibration: Observed vs. Predicted")
axes[0].legend(loc="lower right", fontsize=8.5)

axes[1].barh(y_idx, sub_df["roc_auc"], height=0.55, color="#006f94", alpha=0.88)
axes[1].axvline(0.5, color="#888888", linestyle=":", linewidth=1)
overall_auc = float(evaluate_probabilities(y_true, oof_tuned_xgb)["roc_auc"])
axes[1].axvline(overall_auc, color="#c2500c", linestyle="--", linewidth=1.3, label=f"Overall ROC-AUC ({overall_auc:.3f})")
for i, v in enumerate(sub_df["roc_auc"]):
    axes[1].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8.5)
axes[1].set_xlim(0.48, 0.80)
axes[1].set_xlabel("Out-of-Fold ROC-AUC")
axes[1].set_title("Model Discrimination Across Tactical Contexts")
axes[1].legend(loc="lower right", fontsize=8.5)

plt.tight_layout()
plt.savefig(OUT_DIR / "conditional_subgroups_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
"""
        ),
        md_cell(
            """
## 8. Final-Phase Deliverable D: Coach-Friendly Decision Metrics (Top-k Lift & 10-Decile Risk Chart)

Translates PR-AUC into intuitive coaching numbers: *"In the top 10% highest-risk situations flagged by our model, how many times more often do defenders tackle compared to average, and what share of all tackles do we capture?"*
"""
        ),
        code_cell(
            """
topk_base = compute_topk_lift_metrics(y_true, oof_store["Baseline PDF | LogReg (unweighted)"])
topk_base.insert(0, "model", "Baseline LogReg (PDF)")
topk_tuned = compute_topk_lift_metrics(y_true, oof_tuned_xgb)
topk_tuned.insert(0, "model", "Tuned Enriched XGBoost")

topk_cmp = pd.concat([topk_base, topk_tuned], ignore_index=True)
topk_cmp.to_csv(OUT_DIR / "topk_lift_comparison.csv", index=False)
print("=== Coach-Friendly Precision@Top-k%, Capture Rate & Lift over Base Rate ===")
display(topk_cmp.round(3))

dec_tuned = compute_decile_lift_table(y_true, oof_tuned_xgb, n_bins=10)
dec_base = compute_decile_lift_table(y_true, oof_store["Baseline PDF | LogReg (unweighted)"], n_bins=10)
dec_tuned.to_csv(OUT_DIR / "decile_lift_table.csv", index=False)
print("\\n=== 10-Decile Risk Table (Decile 10 = Highest Predicted Risk) ===")
display(dec_tuned.round(3))

# 2-panel Coach-Facing Lift & Cumulative Capture Figure
fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
base_pct = 100.0 * y_true.mean()

# Left: Observed vs Predicted Tackle Rate per Decile (ordered 10 -> 1 or 1 -> 10)
dec_asc = dec_tuned.sort_values("decile")
x = np.arange(len(dec_asc))
axes[0].bar(x - 0.18, dec_asc["observed_rate_pct"], width=0.36, color="#c2500c", alpha=0.88, label="Observed Tackle Rate (%)")
axes[0].bar(x + 0.18, dec_asc["mean_pred_pct"], width=0.36, color="#006f94", alpha=0.85, label="Predicted Mean Prob (%)")
axes[0].axhline(base_pct, color="#333333", linestyle="--", linewidth=1.2, label=f"Dataset Average ({base_pct:.2f}%)")
top_lift = float(dec_tuned.iloc[0]["lift_vs_base"])
axes[0].text(9 - 0.18, float(dec_asc.iloc[-1]["observed_rate_pct"]) + 0.5, f"{top_lift:.2f}x lift", ha="center", fontweight="bold", color="#c2500c", fontsize=9.5)
axes[0].set_xticks(x)
axes[0].set_xticklabels([f"D{d}" for d in dec_asc["decile"]])
axes[0].set_xlabel("Predicted Risk Decile (D1 = Lowest Risk, D10 = Highest Risk)")
axes[0].set_ylabel("Tackle Rate (%)")
axes[0].set_title("Tackle Rate & Calibration Across Predicted Risk Deciles")
axes[0].legend(fontsize=8.5)

# Right: Cumulative Gains / Capture Curve
pct_pop = np.concatenate([[0], np.arange(10, 101, 10)])
cap_tuned = np.concatenate([[0], dec_tuned["cum_tackle_capture_pct"].to_numpy()])
cap_base = np.concatenate([[0], dec_base["cum_tackle_capture_pct"].to_numpy()])
axes[1].plot(pct_pop, cap_tuned, marker="o", linewidth=2.3, color="#c2500c", label="Tuned Enriched XGBoost")
axes[1].plot(pct_pop, cap_base, marker="s", linewidth=2.0, color="#006f94", linestyle="-.", label="Baseline LogReg (PDF)")
axes[1].plot([0, 100], [0, 100], "k--", alpha=0.45, label="Random Baseline")
axes[1].axvline(10, color="#666666", linestyle=":", alpha=0.6)
axes[1].annotate(
    f"Top 10% captures {cap_tuned[1]:.1f}% of all tackles",
    xy=(10, cap_tuned[1]), xytext=(26, cap_tuned[1] - 4),
    arrowprops={"arrowstyle": "->", "color": "#c2500c"},
    fontsize=9.5, fontweight="bold", color="#c2500c",
)
axes[1].set_xlabel("Top % of Situations Flagged (Ranked by Predicted Risk)")
axes[1].set_ylabel("Cumulative % of All Future Tackles Captured")
axes[1].set_title("Cumulative Tackle Capture Curve (Gains Chart)")
axes[1].legend(loc="lower right", fontsize=8.5)
axes[1].grid(alpha=0.25)

plt.tight_layout()
plt.savefig(OUT_DIR / "decile_lift_and_gains.png", dpi=150, bbox_inches="tight")
plt.show()
"""
        ),
        md_cell(
            """
## 9. Final-Phase Deliverable E: 3 Real StatsBomb 360 Freeze-Frame Case Studies (`mplsoccer` + Local TreeSHAP)

Selects three concrete **held-out match moments** (matches never seen during `xgb_fold0` training):
1. **True Positive:** High-risk predicted tackle where the defender indeed tackled within 3 s.
2. **True Negative:** Low-risk tactical hold (e.g., defender close inside the defending box who stayed on their feet).
3. **False Positive:** High-risk predicted tackle where no tackle occurred — visually illustrating why static freeze frames without closing speed or carrier pass intent hit a ~`0.69` ROC-AUC ceiling.
"""
        ),
        code_cell(
            """
df_val0 = df.iloc[va_idx_0].reset_index(drop=True)
val0_probs = xgb_fold0.predict_proba(df_val0)[:, 1]
cases_df = select_case_studies(df_val0, val0_probs)
cases_df.to_csv(OUT_DIR / "selected_case_studies.csv", index=False)

display(
    cases_df[
        [
            "case_role", "tournament_slug", "match_id", "minute", "second",
            "attacking_team", "defending_team", "defender_dist_m", "dist_to_touchline_m",
            "second_defender_dist_m", "in_defending_box", "label", "pred_prob",
        ]
    ].round(3)
)

local_shaps, base_log_odds = compute_local_shap_contributions(xgb_fold0, cases_df)


def load_freeze_frame_for_event(match_id: int, event_id: str):
    \"\"\"Load exact 360 freeze frame for one event from Notebook 01 cache or statsbombpy fallback.\"\"\"
    if FRAMES_DIR is not None:
        fp = Path(FRAMES_DIR) / f"{match_id}.parquet"
        if fp.exists():
            fr = pd.read_parquet(fp)
            sub = fr[fr["id"] == event_id]
            if not sub.empty:
                return sub
    try:
        from statsbombpy import sb
        fr = sb.frames(match_id=int(match_id), fmt="dataframe")
        sub = fr[fr["id"] == event_id]
        if not sub.empty:
            return sub
    except Exception:
        pass
    return None


fig, axes = plt.subplots(len(cases_df), 2, figsize=(16.5, 5.2 * len(cases_df)), gridspec_kw={"width_ratios": [1.35, 1.0]})
if len(cases_df) == 1:
    axes = np.asarray([axes])

pitch = Pitch(pitch_type="statsbomb", pitch_color="#f7f7f7", line_color="#44444a", linewidth=1.2)

for row_i in range(len(cases_df)):
    c = cases_df.iloc[row_i]
    ax_p = axes[row_i, 0]
    ax_s = axes[row_i, 1]
    pitch.draw(ax=ax_p)

    cx_yd, cy_yd = float(c["carrier_x_yd"]), float(c["carrier_y_yd"])
    dx_yd, dy_yd = float(c["defender_x_m"]) / YARDS_TO_METRES, float(c["defender_y_m"]) / YARDS_TO_METRES

    fr_sub = load_freeze_frame_for_event(int(c["match_id"]), str(c["event_id"]))
    if fr_sub is not None and not fr_sub.empty:
        # Visible camera cone polygon
        if "visible_area" in fr_sub.columns:
            va = fr_sub["visible_area"].iloc[0]
            try:
                if va is not None and len(va) >= 6:
                    pts = np.asarray(va, dtype=float).reshape(-1, 2)
                    pitch.polygon([pts], color="#d9edf4", alpha=0.38, ax=ax_p, zorder=1)
            except Exception:
                pass
        # Plot visible players
        locs = [loc for loc in fr_sub["location"] if loc is not None and len(loc) >= 2]
        if locs:
            xy = np.asarray([[float(l[0]), float(l[1])] for l in locs])
            tm = fr_sub["teammate"].to_numpy(dtype=bool)
            kp = fr_sub["keeper"].to_numpy(dtype=bool) if "keeper" in fr_sub.columns else np.zeros(len(xy), dtype=bool)
            ax_p.scatter(xy[tm, 0], xy[tm, 1], s=105, c="#1f77b4", edgecolors="white", linewidth=1.2, zorder=3, label="Attacking team")
            ax_p.scatter(xy[~tm & ~kp, 0], xy[~tm & ~kp, 1], s=105, c="#c2500c", edgecolors="white", linewidth=1.2, zorder=3, label="Defending team")
            if np.any(~tm & kp):
                ax_p.scatter(xy[~tm & kp, 0], xy[~tm & kp, 1], s=115, marker="s", c="#5c5c62", edgecolors="white", linewidth=1.2, zorder=3, label="Def. GK")

    # Highlight Ball Carrier & Nearest Defender + Distance Segment
    ax_p.scatter([cx_yd], [cy_yd], s=210, marker="*", c="#ffd166", edgecolors="#18181c", linewidth=1.2, zorder=5, label="Ball carrier")
    ax_p.scatter([dx_yd], [dy_yd], s=175, facecolors="none", edgecolors="#18181c", linewidth=2.2, zorder=5, label="Nearest defender")
    ax_p.plot([cx_yd, dx_yd], [cy_yd, dy_yd], color="#18181c", linestyle="--", linewidth=1.8, zorder=4)

    outcome_str = f"TACKLE in {c['time_to_tackle_s']:.1f}s" if int(c["label"]) == 1 else "HOLD / NO TACKLE"
    ax_p.set_title(
        f"{c['case_role']}  |  {c['attacking_team']} vs {c['defending_team']} ({int(c['minute'])}:{int(c['second']):02d})\\n"
        f"Pred Prob = {100*c['pred_prob']:.1f}%  |  Actual: {outcome_str}  |  d1={c['defender_dist_m']:.1f}m, d2={c['second_defender_dist_m']:.1f}m, touchline={c['dist_to_touchline_m']:.1f}m",
        fontsize=10, fontweight="bold",
    )
    if row_i == 0:
        ax_p.legend(loc="lower left", fontsize=8, framealpha=0.92, ncol=2)

    # Right Panel: Local TreeSHAP Top-8 Feature Contributions
    top_sh = local_shaps[row_i].head(8).iloc[::-1]
    colors = ["#c2500c" if v > 0 else "#006f94" for v in top_sh["shap_value"]]
    y_lbls = [
        f"{f} = {v:.2f}" if isinstance(v, (int, float, np.floating, np.integer)) else f"{f} = {v}"
        for f, v in zip(top_sh["feature"], top_sh["value"])
    ]
    ax_s.barh(y_lbls, top_sh["shap_value"], color=colors, alpha=0.88)
    ax_s.axvline(0.0, color="#222222", linewidth=1.0)
    ax_s.set_xlabel("Local SHAP Contribution to Tackle Log-Odds (+ raises / - lowers risk)")
    ax_s.set_title(f"Why Tuned XGBoost Predicted {100*c['pred_prob']:.1f}% (Base Rate: {100*y_true.mean():.1f}%)", fontsize=10)
    ax_s.grid(axis="x", alpha=0.25)

plt.tight_layout()
plt.savefig(OUT_DIR / "freeze_frame_case_studies.png", dpi=150, bbox_inches="tight")
plt.show()
"""
        ),
        md_cell(
            """
## 10. `mplsoccer` Spatial Pitch Maps: Observed vs. Tuned XGBoost Predicted & Residuals
"""
        ),
        code_cell(
            """
df_plot = df.copy()
df_plot["pred_xgb"] = oof_tuned_xgb

fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
min_bin_count = 15 if len(df_plot) > 10000 else 5

pitch = Pitch(pitch_type="statsbomb", line_color="#222222", pitch_color="#f7f7f7")
bs_cnt = pitch.bin_statistic(df_plot["carrier_x_yd"], df_plot["carrier_y_yd"], statistic="count", bins=(6, 4))
bs_act = pitch.bin_statistic(
    df_plot["carrier_x_yd"], df_plot["carrier_y_yd"], values=df_plot["label"], statistic="mean", bins=(6, 4)
)
bs_pred = pitch.bin_statistic(
    df_plot["carrier_x_yd"], df_plot["carrier_y_yd"], values=df_plot["pred_xgb"], statistic="mean", bins=(6, 4)
)

mask = bs_cnt["statistic"] >= min_bin_count
act_pct = np.where(mask, bs_act["statistic"] * 100.0, np.nan)
pred_pct = np.where(mask, bs_pred["statistic"] * 100.0, np.nan)
res_pct = act_pct - pred_pct

vmax = float(np.nanpercentile(np.concatenate([act_pct.ravel(), pred_pct.ravel()]), 98))
bs_act["statistic"] = act_pct
bs_pred["statistic"] = pred_pct
bs_res = dict(bs_act)
bs_res["statistic"] = res_pct

panels = [
    (axes[0], bs_act, "YlOrRd", 0.0, vmax, "{:.1f}%", "Observed Future Tackle Rate (%)"),
    (axes[1], bs_pred, "YlOrRd", 0.0, vmax, "{:.1f}%", "Predicted Tackle Prob — Tuned XGBoost OOF (%)"),
    (axes[2], bs_res, "coolwarm", -3.0, 3.0, "{:+.1f}%", "Residual: Observed - Predicted (pp)"),
]
for ax, stat, cmap, vmin, vmax_i, fmt, title in panels:
    pitch.draw(ax=ax)
    hm = pitch.heatmap(stat, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax_i, edgecolors="#cccccc", alpha=0.88)
    pitch.label_heatmap(stat, color="#111111", fontsize=8.5, ax=ax, ha="center", va="center", str_format=fmt)
    fig.colorbar(hm, ax=ax, fraction=0.035, pad=0.02)
    ax.set_title(title)

plt.suptitle("Spatial Evaluation by Pitch Zone (Ball Carrier Attacks Left -> Right)", y=1.02, fontsize=13)
plt.tight_layout()
plt.savefig(OUT_DIR / "pitch_maps_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
plt.show()
"""
        ),
        md_cell(
            """
## 11. Full `3 x 3` Sensitivity Analysis (Defender Radius x Tackle Time Window)

Evaluates **Baseline LogReg vs. Tuned Enriched XGBoost** and **VIF-clean Odds-Ratio stability** (`defender_dist_m`, `dist_to_touchline_m`, `is_goal_side`) across all 9 radius x time-window datasets.
"""
        ),
        code_cell(
            """
if not SENS_FILES:
    print("No sensitivity Parquet files found (ensure BUILD_SENSITIVITY_GRID = True in Notebook 01).")
else:
    sens_rows = []
    pattern = re.compile(r"r([0-9.]+)m_w([0-9.]+)s")
    for p in sorted(SENS_FILES):
        m = pattern.search(p.name)
        if not m:
            continue
        r_m = float(m.group(1))
        w_s = float(m.group(2))
        s_df = pd.read_parquet(p)
        s_splits = max(2, min(N_CV_SPLITS, int(s_df["match_id"].nunique())))

        lr_ov, _, _ = evaluate_model_cv(s_df, lambda: build_logistic_pipeline(), n_splits=s_splits)
        xgb_enr_ov, _, _ = evaluate_model_cv(s_df, make_tuned_xgb, n_splits=s_splits)

        lr_fit = make_enriched_logreg()
        lr_fit.fit(s_df, s_df["label"].to_numpy(dtype=int))
        or_tbl = extract_logistic_odds_ratios(lr_fit).set_index("feature")["odds_ratio"]

        sens_rows.append(
            {
                "defender_radius_m": r_m,
                "tackle_window_s": w_s,
                "n_rows": len(s_df),
                "n_positives": int(s_df["label"].sum()),
                "tackle_rate_pct": 100.0 * s_df["label"].mean(),
                "base_logreg_roc": lr_ov["roc_auc"],
                "tuned_xgb_roc": xgb_enr_ov["roc_auc"],
                "tuned_xgb_pr": xgb_enr_ov["pr_auc"],
                "tuned_xgb_brier": xgb_enr_ov["brier_score"],
                "or_defender_dist_sd": float(or_tbl.get("num__defender_dist_m", np.nan)),
                "or_touchline_dist_sd": float(or_tbl.get("num__dist_to_touchline_m", np.nan)),
                "or_is_goal_side": float(or_tbl.get("bin__is_goal_side", np.nan)),
            }
        )

    sens_model_df = pd.DataFrame(sens_rows).sort_values(["defender_radius_m", "tackle_window_s"]).reset_index(drop=True)
    sens_model_df.to_csv(OUT_DIR / "sensitivity_model_comparison.csv", index=False)
    display(sens_model_df.round(4))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, col, title, fmt in [
        (axes[0], "tuned_xgb_roc", "Tuned Enriched XGBoost ROC-AUC", ".3f"),
        (axes[1], "tuned_xgb_pr", "Tuned Enriched XGBoost PR-AUC", ".3f"),
        (axes[2], "or_is_goal_side", "VIF-Clean LogReg OR: is_goal_side (1 vs 0)", ".2f"),
    ]:
        piv = sens_model_df.pivot(index="defender_radius_m", columns="tackle_window_s", values=col)
        sns.heatmap(piv, annot=True, fmt=fmt, cmap="YlGnBu", ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Tackle Time Window (s)")
        ax.set_ylabel("Defender Radius Threshold (m)")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "sensitivity_grid_heatmaps.png", dpi=150, bbox_inches="tight")
    plt.show()
"""
        ),
    ]
    return _wrap_nb(cells)


def main() -> None:
    NB1_PATH.parent.mkdir(parents=True, exist_ok=True)
    nb1 = build_notebook_01()
    nb2 = build_notebook_02()
    NB1_PATH.write_text(json.dumps(nb1, indent=2), encoding="utf-8")
    NB2_PATH.write_text(json.dumps(nb2, indent=2), encoding="utf-8")
    print(f"Generated Notebook 01: {NB1_PATH} ({len(nb1['cells'])} cells)")
    print(f"Generated Notebook 02: {NB2_PATH} ({len(nb2['cells'])} cells)")


if __name__ == "__main__":
    main()
