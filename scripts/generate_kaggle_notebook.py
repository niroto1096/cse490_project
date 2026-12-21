"""Generate BOTH self-contained, Kaggle-ready Jupyter notebooks from the verified src/ modules.

Running this script produces:
    1. notebooks/01_statsbomb_360_audit_and_pipeline.ipynb
       -> 166-match StatsBomb 360 audit, data-cleaning funnel (dropping corrupted flipped 360
          frames & simultaneous dt==0.0 contact events), enriched leak-free 360 spatial &
          pre-event feature extraction, and dataset export (main, raw cd=0s, and 3x3 grid)
    2. notebooks/02_modeling_sensitivity_and_interpretation.ipynb
       -> Auto-discovers Parquet outputs from Notebook 01 (Kaggle Input or local), then runs:
          Baseline PDF (Sec 4.3) vs Enriched 360 comparison across LogReg, HistGB, and XGBoost
          (Grouped CV & LOTO), leakage/framing ablations, calibration & PR/ROC curves, VIF +
          LogReg odds ratios with 95% CIs (both tiers), OOF permutation importance, TreeSHAP,
          mplsoccer actual vs. predicted pitch maps, and full 3x3 sensitivity modeling.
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
4. Click **Save Version -> Save & Run All**, then attach this notebook's output to **Notebook 02** (`+ Add Input -> Your Work -> Notebook 01`) so every modeling, SHAP, and sensitivity run takes only ~1-2 minutes without re-downloading data!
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

Key methodological safeguards (refined after our initial 166-match audit):
- **Unit conversion & alignment:** StatsBomb yards (`120 x 80`) converted to metres (`109.728 x 73.152`); defending `Duel (Tackle)` coordinates inverted `(120 - x, 80 - y)` into the ball carrier's attacking frame.
- **Corrupted 360 frame guard (`DROP_FLIPPED_FRAMES = True`):** On simultaneous opposing `Duel`/`Dribble` events (~1.7% of rows), StatsBomb can store the freeze frame in the defending event's orientation with both coordinates *and* `teammate` flags inverted (which otherwise misidentifies the ball carrier as a defender at ~0.15 m). Dropping these corrupted frames eliminates that artifact completely.
- **Strict pre-decision framing (`EXCLUDE_SIMULTANEOUS_TACKLES = True`):** Excludes simultaneous `dt == 0.0` tackle-contact rows so every `label = 1` is a strictly future tackle (`0 < dt <= 3.0 s`) and every `label = 0` is genuinely un-tackled at `t = 0` and across the window.
- **Deduplication:** Collapses simultaneous `Ball Receipt*` + `Carry` pairs and applies a per-`(period, possession, anonymous_carrier)` cooldown (`2.0 s`), never exporting player names/IDs (Proposal Sec. 4.6).
- **Two leak-free feature tiers extracted into the Parquet:**
  1. **Proposal Section 4.3 Baseline Features** (all 6 specified groups).
  2. **Enriched 360 Spatial & Pre-Event Features** (touchline/byline distance, continuous defender-goal cosine angle, showing-outside touchline trap, 2nd-nearest defender distance & cover gap, defenders within 5 m & goal-side within 10 m, nearest attacking passing option distance, local density ratio, strictly prior-event ball speed & forward progression, possession elapsed time, and `play_pattern`).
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

Confirms:
1. **Zero corrupted flipped frames** and **zero simultaneous `dt == 0.0` tackle-contact rows** remain in the clean pre-decision dataset.
2. **Tackle duplication ratio** drops cleanly from raw (`cd=0s`) to deduplicated (`cd=2s`).
3. **All 9 (`3 x 3`) sensitivity datasets** are built with the exact same leak-free pre-decision rules.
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

# Save audit summary tables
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
# Notebook 02: Modeling, Feature Engineering Lift, Sensitivity & Interpretation

**Team:** Varchester Penaited (CSE490D)  
**Project:** *Tackle or Hold? Predicting Defenders' Tackling Decisions from Freeze-Frame Data*

### What This Notebook Evaluates (100% Leak-Free Pre-Decision Dataset)
1. **Two-Tier Feature Comparison (Match-Grouped 5-Fold CV & LOTO):**
   - **Tier 1 — Proposal Section 4.3 Baseline Features** (exact 6 feature groups from the proposal)
   - **Tier 2 — Enriched StatsBomb 360 Spatial + Pre-Event Context Features** (touchline distance, 2nd-defender cover, continuous defender-goal cosine angle, touchline trap, nearest passing outlet, prior-event ball speed/progression, possession elapsed time, `play_pattern`)
   - Tested across **Logistic Regression**, **HistGradientBoosting**, and **XGBoost** (unweighted & balanced).
2. **Calibration, ROC & Precision-Recall Curves** (out-of-fold predictions).
3. **Full Interpretability Suite:** VIF + Odds Ratios with 95% Wald CIs (both Baseline & Enriched LogReg), Out-of-Fold Permutation Importance, and Out-of-Sample TreeSHAP (beeswarm + spatial dependence plots).
4. **`mplsoccer` Spatial Evaluation:** Observed vs. Predicted Tackle Probability & Calibration Residuals.
5. **Full `3 x 3` Sensitivity Analysis** across all 9 radius x time-window Parquet datasets.

### Kaggle Quick-Start Instructions
1. Attach your newly saved **Notebook 01** output (`+ Add Input -> Your Work -> Notebook 01`).
2. Toggle **Internet = ON** (for `pip install mplsoccer`).
3. Click **Save Version -> Save & Run All** (~2 min on all 166 matches!).
"""
        ),
        code_cell(
            """
# Install mplsoccer (and ensure xgboost/shap are available)
!pip install -q mplsoccer xgboost shap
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
    \"\"\"Auto-discover main, raw, and sensitivity Parquet files across Kaggle Input, Working, or Local.\"\"\"
    search_roots = [
        Path("/kaggle/input"),
        Path("/kaggle/working/processed"),
        Path("/kaggle/working/data_cache/processed"),
        Path("data/processed"),
    ]
    main_path = None
    raw_path = None
    sens_files = []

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
            "On Kaggle, click '+ Add Input -> Your Work' and attach Notebook 01's saved output."
        )
    return main_path, raw_path, sens_files


MAIN_PATH, RAW_PATH, SENS_FILES = discover_datasets()
print(f"Main dataset:      {MAIN_PATH}")
print(f"Raw reference:     {RAW_PATH}")
print(f"Sensitivity files: {len(SENS_FILES)}")
print(f"Outputs directory: {OUT_DIR}")
"""
        ),
        md_cell(
            """
## 1. Self-Contained Validation & Modeling Modules
"""
        ),
        code_cell(inline_src_module("config.py")),
        code_cell(inline_src_module("validation.py")),
        code_cell(inline_src_module("modeling.py")),
        md_cell(
            """
## 2. Load Clean Pre-Decision Dataset & Verify Zero Artifacts
"""
        ),
        code_cell(
            """
df = pd.read_parquet(MAIN_PATH)
n_matches = df["match_id"].nunique()
n_splits = max(2, min(N_CV_SPLITS, n_matches))

print(f"Rows: {len(df):,} | Matches: {n_matches} | Tournaments: {df['tournament_slug'].nunique()}")
print(f"Positives (strictly future tackle=1): {int(df['label'].sum()):,} ({100.0 * df['label'].mean():.2f}%)")
if "matched_tackle_index" in df.columns:
    n_uniq = int(df.loc[df["label"] == 1, ["match_id", "matched_tackle_index"]].drop_duplicates().shape[0])
    print(f"Unique tackles matched: {n_uniq:,} (duplication ratio: {df['label'].sum() / max(1, n_uniq):.2f}x)")
if "frame_was_flipped" in df.columns:
    print(f"Flipped frames remaining: {int(df['frame_was_flipped'].sum())} (expected: 0)")
if "time_to_tackle_s" in df.columns:
    print(f"Simultaneous dt==0.0 positives remaining: {int((df['time_to_tackle_s'] == 0.0).sum())} (expected: 0)")

has_enriched = all(
    c in df.columns for c in ENRICHED_TREE_NUMERIC_FEATURES + ENRICHED_CATEGORICAL_FEATURES
)
print(f"Enriched 360 spatial + pre-event columns present: {has_enriched}")
if not has_enriched:
    missing_cols = [c for c in ENRICHED_TREE_NUMERIC_FEATURES + ENRICHED_CATEGORICAL_FEATURES if c not in df.columns]
    raise RuntimeError(
        f"Dataset is missing enriched columns: {missing_cols}. "
        "Please re-run the updated Notebook 01 first and refresh the Kaggle Input version!"
    )

print("\\nBy Tournament:")
display(
    df.groupby("tournament_slug").agg(
        matches=("match_id", "nunique"),
        rows=("label", "count"),
        positives=("label", "sum"),
        tackle_rate_pct=("label", lambda s: 100.0 * s.mean()),
    ).round(2)
)

print("\\nKey Enriched Feature Summary:")
show_cols = [
    "defender_dist_m",
    "dist_to_touchline_m",
    "defender_goal_angle_cos",
    "second_defender_dist_m",
    "defender_cover_gap_m",
    "nearest_att_option_dist_m",
    "n_def_teammates_10m",
    "n_att_opponents_10m",
    "possession_elapsed_s",
    "prev_event_dt_s",
    "prev_ball_dx_m",
    "prev_ball_speed_mps",
]
display(df[show_cols].describe().T[["mean", "std", "min", "50%", "max"]].round(2))
"""
        ),
        md_cell(
            """
## 3. Main Comparison: Proposal Baseline Features vs. Enriched 360 Features (5-Fold Match-Grouped CV)

Evaluates all 3 model families (**Logistic Regression**, **HistGradientBoosting**, **XGBoost**) on both feature tiers, plus balanced class weighting to document calibration impact.
"""
        ),
        code_cell(
            """
def make_enriched_logreg():
    return build_logistic_pipeline(
        continuous_features=ENRICHED_LOGREG_CONTINUOUS_FEATURES,
        binary_features=ENRICHED_LOGREG_BINARY_FEATURES,
        categorical_features=ENRICHED_CATEGORICAL_FEATURES,
    )


def make_enriched_hgb():
    return build_hgb_pipeline(
        numeric_features=ENRICHED_TREE_NUMERIC_FEATURES,
        categorical_features=ENRICHED_CATEGORICAL_FEATURES,
        random_state=RANDOM_STATE,
    )


def make_enriched_xgb():
    return build_xgb_pipeline(
        numeric_features=ENRICHED_TREE_NUMERIC_FEATURES,
        categorical_features=ENRICHED_CATEGORICAL_FEATURES,
        random_state=RANDOM_STATE,
    )


model_specs = [
    # Tier 1: Proposal Section 4.3 Baseline Features
    ("Baseline PDF", "LogReg (unweighted)", lambda: build_logistic_pipeline(), False),
    ("Baseline PDF", "LogReg (balanced)", lambda: build_logistic_pipeline(), True),
    ("Baseline PDF", "HistGB (unweighted)", lambda: build_hgb_pipeline(random_state=RANDOM_STATE), False),
    ("Baseline PDF", "XGBoost (unweighted)", lambda: build_xgb_pipeline(random_state=RANDOM_STATE), False),
    # Tier 2: Enriched Leak-Free 360 Spatial + Pre-Event Features
    ("Enriched 360", "LogReg (unweighted)", make_enriched_logreg, False),
    ("Enriched 360", "HistGB (unweighted)", make_enriched_hgb, False),
    ("Enriched 360", "XGBoost (unweighted)", make_enriched_xgb, False),
    ("Enriched 360", "XGBoost (balanced)", make_enriched_xgb, True),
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
    [
        "feature_set",
        "model",
        "roc_auc",
        "roc_auc_fold_std",
        "pr_auc",
        "pr_auc_fold_std",
        "log_loss",
        "brier_score",
        "n_samples",
        "n_positives",
    ]
]
cv_df.to_csv(OUT_DIR / "cv_model_comparison.csv", index=False)
print(f"Match-Grouped {n_splits}-Fold CV Results (100% Leak-Free Pre-Decision Dataset):")
display(cv_df.round(4))

# Print exact lift from Enriched 360 features over Proposal Baseline for each unweighted model
lift_rows = []
for m in ["LogReg (unweighted)", "HistGB (unweighted)", "XGBoost (unweighted)"]:
    b = cv_df[(cv_df["feature_set"] == "Baseline PDF") & (cv_df["model"] == m)].iloc[0]
    e = cv_df[(cv_df["feature_set"] == "Enriched 360") & (cv_df["model"] == m)].iloc[0]
    lift_rows.append(
        {
            "model": m,
            "baseline_roc_auc": b["roc_auc"],
            "enriched_roc_auc": e["roc_auc"],
            "delta_roc_auc": e["roc_auc"] - b["roc_auc"],
            "baseline_pr_auc": b["pr_auc"],
            "enriched_pr_auc": e["pr_auc"],
            "delta_pr_auc": e["pr_auc"] - b["pr_auc"],
            "delta_brier": e["brier_score"] - b["brier_score"],
        }
    )
lift_df = pd.DataFrame(lift_rows)
lift_df.to_csv(OUT_DIR / "feature_engineering_lift.csv", index=False)
print("\\nFeature Engineering Lift (Enriched 360 minus Proposal Section 4.3 Baseline):")
display(lift_df.round(4))
"""
        ),
        md_cell(
            """
## 4. Leave-One-Tournament-Out (LOTO) Robustness Check (Both Feature Tiers)

Train on two tournaments and test on the held-out third tournament across Euro 2020, World Cup 2022, and Euro 2024.
"""
        ),
        code_cell(
            """
loto_specs = [
    ("Baseline PDF", "LogReg", lambda: build_logistic_pipeline()),
    ("Baseline PDF", "HistGB", lambda: build_hgb_pipeline(random_state=RANDOM_STATE)),
    ("Baseline PDF", "XGBoost", lambda: build_xgb_pipeline(random_state=RANDOM_STATE)),
    ("Enriched 360", "LogReg", make_enriched_logreg),
    ("Enriched 360", "HistGB", make_enriched_hgb),
    ("Enriched 360", "XGBoost", make_enriched_xgb),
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
## 5. Framing & Leakage Ablation Checks

Confirms robustness across key framing choices on the clean pre-decision dataset:
1. Enriched 360 (main clean dataset)
2. Proposal Baseline features only
3. Excluding remaining `Dribble` rows (`Carry` + `Ball Receipt*` only)
4. Adding `event_type` (demonstrates event-taxonomy effect when `Ball Receipt*` = one-touch passes vs `Carry`)
5. Raw un-deduplicated dataset (`cd=0s`)
"""
        ),
        code_cell(
            """
ablation_rows = []

m1, _, _ = evaluate_model_cv(df, make_enriched_xgb, n_splits=n_splits)
m1["ablation"] = "1. Enriched 360 (Main Clean, cd=2s)"
ablation_rows.append(m1)

m2, _, _ = evaluate_model_cv(
    df, lambda: build_xgb_pipeline(random_state=RANDOM_STATE), n_splits=n_splits
)
m2["ablation"] = "2. Baseline PDF Features Only (cd=2s)"
ablation_rows.append(m2)

df_no_drib = df[df["event_type"] != "Dribble"].reset_index(drop=True)
if len(df_no_drib) > 50 and df_no_drib["label"].sum() >= 5:
    m3, _, _ = evaluate_model_cv(df_no_drib, make_enriched_xgb, n_splits=n_splits)
    m3["ablation"] = "3. Enriched 360 — Exclude Dribble (Carry + Ball Receipt*)"
    ablation_rows.append(m3)

m4, _, _ = evaluate_model_cv(
    df,
    lambda: build_xgb_pipeline(
        numeric_features=ENRICHED_TREE_NUMERIC_FEATURES,
        categorical_features=ENRICHED_CATEGORICAL_FEATURES + ["event_type"],
        random_state=RANDOM_STATE,
    ),
    n_splits=n_splits,
)
m4["ablation"] = "4. Enriched 360 + event_type (event-taxonomy check)"
ablation_rows.append(m4)

if RAW_PATH is not None and Path(RAW_PATH).exists():
    df_raw = pd.read_parquet(RAW_PATH)
    m5, _, _ = evaluate_model_cv(df_raw, make_enriched_xgb, n_splits=n_splits)
    m5["ablation"] = "5. Enriched 360 on Raw un-deduplicated (cd=0s)"
    ablation_rows.append(m5)

abl_df = pd.DataFrame(ablation_rows)[
    ["ablation", "roc_auc", "pr_auc", "log_loss", "brier_score", "n_samples", "n_positives", "positive_rate"]
]
abl_df.to_csv(OUT_DIR / "framing_ablations.csv", index=False)
display(abl_df.round(4))
"""
        ),
        md_cell(
            """
## 6. Calibration, ROC, and Precision-Recall Curves (Baseline vs. Enriched 360)
"""
        ),
        code_cell(
            """
y_true = df["label"].to_numpy(dtype=int)
fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

cal_keys = [
    ("Baseline PDF | LogReg (unweighted)", "Baseline LogReg"),
    ("Baseline PDF | XGBoost (unweighted)", "Baseline XGBoost"),
    ("Enriched 360 | XGBoost (unweighted)", "Enriched XGBoost"),
    ("Enriched 360 | XGBoost (balanced)", "Enriched XGBoost (balanced)"),
]
for key, label in cal_keys:
    CalibrationDisplay.from_predictions(
        y_true, oof_store[key], n_bins=10, strategy="quantile", name=label, ax=axes[0]
    )
axes[0].set_title("Out-of-Fold Calibration (Unweighted vs Balanced)")

curve_keys = [
    ("Baseline PDF | LogReg (unweighted)", "Baseline LogReg"),
    ("Baseline PDF | XGBoost (unweighted)", "Baseline XGBoost"),
    ("Enriched 360 | LogReg (unweighted)", "Enriched LogReg"),
    ("Enriched 360 | HistGB (unweighted)", "Enriched HistGB"),
    ("Enriched 360 | XGBoost (unweighted)", "Enriched XGBoost"),
]
for key, label in curve_keys:
    RocCurveDisplay.from_predictions(y_true, oof_store[key], name=label, ax=axes[1])
axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
axes[1].set_title("Out-of-Fold ROC Curves (Clean Pre-Decision)")

for key, label in curve_keys:
    PrecisionRecallDisplay.from_predictions(y_true, oof_store[key], name=label, ax=axes[2])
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
## 7. Interpretability: Odds Ratios (VIF + 95% CIs), Permutation Importance & TreeSHAP

1. **7A — Logistic Regression Odds Ratios:** Reports both Proposal Baseline Odds Ratios and Enriched 360 Odds Ratios (with VIF verification and 95% Wald CIs).
2. **7B — Out-of-Fold Permutation Importance:** Computed strictly on held-out match-grouped CV folds (PR-AUC & ROC-AUC drop) for Enriched XGBoost.
3. **7C — Out-of-Sample TreeSHAP:** Grouped raw-feature importance, beeswarm summary, and spatial dependence plots for `defender_dist_m`, `dist_to_touchline_m`, `defender_goal_angle_cos`, and `second_defender_dist_m`.
"""
        ),
        code_cell(
            """
# 7A. VIF & Odds Ratios — Proposal Baseline AND Enriched 360 Logistic Regression
print("=== Baseline PDF Logistic Regression: VIF ===")
display(compute_vif_table(df).round(2))
lr_base = build_logistic_pipeline()
lr_base.fit(df, y_true)
odds_base = extract_logistic_odds_ratios(lr_base, X_fit=df)
odds_base.to_csv(OUT_DIR / "logreg_odds_ratios_baseline.csv", index=False)

print("\\n=== Enriched 360 Logistic Regression: VIF ===")
display(
    compute_vif_table(
        df, numeric_cols=ENRICHED_LOGREG_CONTINUOUS_FEATURES + ENRICHED_LOGREG_BINARY_FEATURES
    ).round(2)
)
lr_enr = make_enriched_logreg()
lr_enr.fit(df, y_true)
odds_enr = extract_logistic_odds_ratios(lr_enr, X_fit=df)
odds_enr.to_csv(OUT_DIR / "logreg_odds_ratios_enriched.csv", index=False)
display(odds_enr.round(4))

# Forest plot of Enriched Logistic Regression Odds Ratios (top significant + spatial predictors)
plot_or = odds_enr.sort_values("odds_ratio", ascending=True).copy()
clean_labels = [
    f"{f.replace('num__', '').replace('bin__', '').replace('cat__', '')} ({u})"
    for f, u in zip(plot_or["feature"], plot_or["unit"])
]
fig, ax = plt.subplots(figsize=(10, max(7, 0.34 * len(plot_or))))
y_pos = np.arange(len(plot_or))
ax.errorbar(
    plot_or["odds_ratio"],
    y_pos,
    xerr=[
        plot_or["odds_ratio"] - plot_or["or_ci_low"],
        plot_or["or_ci_high"] - plot_or["odds_ratio"],
    ],
    fmt="o",
    color="#1f77b4",
    ecolor="#666666",
    capsize=3,
)
ax.axvline(1.0, color="crimson", linestyle="--", linewidth=1.2)
ax.set_yticks(y_pos)
ax.set_yticklabels(clean_labels, fontsize=8.5)
ax.set_xlabel("Odds Ratio (95% CI) — > 1 increases future tackle likelihood")
ax.set_title("Enriched 360 Logistic Regression Odds Ratios (Leak-Free Pre-Decision)")
plt.tight_layout()
plt.savefig(OUT_DIR / "logreg_odds_ratios_enriched_forest.png", dpi=150, bbox_inches="tight")
plt.show()
"""
        ),
        code_cell(
            """
# 7B. Out-of-Fold Permutation Importance (Enriched XGBoost, PR-AUC & ROC-AUC)
perm_pr = compute_cv_permutation_importance(
    df,
    make_enriched_xgb,
    n_splits=n_splits,
    scoring="average_precision",
    n_repeats=5,
    random_state=RANDOM_STATE,
)
perm_roc = compute_cv_permutation_importance(
    df,
    make_enriched_xgb,
    n_splits=n_splits,
    scoring="roc_auc",
    n_repeats=5,
    random_state=RANDOM_STATE,
)
perm_merged = perm_pr.merge(perm_roc, on="feature", suffixes=("_pr_auc", "_roc_auc"))
perm_merged.to_csv(OUT_DIR / "permutation_importance_enriched_xgb.csv", index=False)
display(perm_merged.head(15).round(5))

top_n = 15
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for ax, col_m, col_s, title in [
    (axes[0], "importance_mean_pr_auc", "importance_std_pr_auc", "OOF Permutation Importance (PR-AUC Drop)"),
    (axes[1], "importance_mean_roc_auc", "importance_std_roc_auc", "OOF Permutation Importance (ROC-AUC Drop)"),
]:
    p_top = perm_merged.sort_values(col_m, ascending=False).head(top_n).sort_values(col_m, ascending=True)
    ax.barh(p_top["feature"], p_top[col_m], xerr=p_top[col_s], color="#2a9d8f", alpha=0.85, capsize=3)
    ax.axvline(0.0, color="#333333", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Mean Metric Drop (across 5 CV folds)")
plt.tight_layout()
plt.savefig(OUT_DIR / "permutation_importance_enriched_xgb.png", dpi=150, bbox_inches="tight")
plt.show()
"""
        ),
        code_cell(
            """
# 7C. TreeSHAP Analysis on Held-Out Matches (Enriched XGBoost)
_, tr_idx_0, va_idx_0 = next(iter_match_grouped_cv(df, n_splits=n_splits))
xgb_fold0 = make_enriched_xgb()
xgb_fold0.fit(df.iloc[tr_idx_0], y_true[tr_idx_0])

shap_res = compute_tree_shap_importance(
    xgb_fold0, df.iloc[va_idx_0], max_rows=SHAP_MAX_ROWS, random_state=RANDOM_STATE
)
shap_grouped = shap_res["grouped_importance"]
shap_grouped.to_csv(OUT_DIR / "shap_grouped_importance_enriched.csv", index=False)
print("Top 15 Grouped Mean(|SHAP|) Importance (Held-Out Matches):")
display(shap_grouped.head(15).round(4))

plt.figure(figsize=(10, 6.5))
shap.summary_plot(
    shap_res["shap_values"],
    shap_res["X_transformed"],
    max_display=16,
    show=False,
)
plt.title("Enriched XGBoost TreeSHAP Summary (Held-Out Matches, Artifact-Free)")
plt.tight_layout()
plt.savefig(OUT_DIR / "shap_beeswarm_enriched_xgb.png", dpi=150, bbox_inches="tight")
plt.show()

# 2x2 Spatial SHAP Dependence Plots for key tactical drivers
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
            feat,
            shap_res["shap_values"],
            shap_res["X_transformed"],
            interaction_index=inter_col,
            ax=ax,
            show=False,
        )
        ax.set_title(f"SHAP Dependence: {feat}")
plt.tight_layout()
plt.savefig(OUT_DIR / "shap_dependence_spatial.png", dpi=150, bbox_inches="tight")
plt.show()
"""
        ),
        md_cell(
            """
## 8. `mplsoccer` Spatial Pitch Maps: Observed vs. Predicted Tackle Probability & Residuals
"""
        ),
        code_cell(
            """
df_plot = df.copy()
df_plot["pred_xgb"] = oof_store["Enriched 360 | XGBoost (unweighted)"]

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
    (axes[1], bs_pred, "YlOrRd", 0.0, vmax, "{:.1f}%", "Predicted Tackle Prob — Enriched XGBoost OOF (%)"),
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
## 9. Full `3 x 3` Sensitivity Analysis (Defender Radius x Tackle Time Window)

Evaluates **Proposal Baseline LogReg vs. Enriched XGBoost** performance and **Odds-Ratio stability** (`defender_dist_m`, `dist_to_touchline_m`, `is_goal_side`) across all 9 label definitions.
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
        xgb_base_ov, _, _ = evaluate_model_cv(
            s_df, lambda: build_xgb_pipeline(random_state=RANDOM_STATE), n_splits=s_splits
        )
        xgb_enr_ov, _, _ = evaluate_model_cv(s_df, make_enriched_xgb, n_splits=s_splits)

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
                "base_xgb_roc": xgb_base_ov["roc_auc"],
                "enr_xgb_roc": xgb_enr_ov["roc_auc"],
                "base_xgb_pr": xgb_base_ov["pr_auc"],
                "enr_xgb_pr": xgb_enr_ov["pr_auc"],
                "enr_xgb_brier": xgb_enr_ov["brier_score"],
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
        (axes[0], "enr_xgb_roc", "Enriched XGBoost ROC-AUC", ".3f"),
        (axes[1], "enr_xgb_pr", "Enriched XGBoost PR-AUC", ".3f"),
        (axes[2], "or_defender_dist_sd", "LogReg OR: Defender Dist (+1 SD)", ".2f"),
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
