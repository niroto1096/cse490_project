# Tackle or Hold? Predicting Defenders' Tackling Decisions from StatsBomb 360 Data

**Team:** Varchester Penaited  
**Course Project:** CSE490D  
**Research Question:** Given the spatial and match situation around a ball carrier, can we predict whether the nearest defender will tackle or hold their position?

## Project Structure

```text
.
├── README.md
├── requirements.txt
├── src/
│   ├── config.py          # Competitions (Euro 2020, WC 2022, Euro 2024), constants, thresholds
│   ├── data_loader.py     # StatsBomb 360 loader with Parquet caching (local & Kaggle)
│   ├── features.py        # Coordinate alignment, deduplication, spatial/context features, labels
│   ├── audit.py           # StatsBomb 360 data audit, leakage/duplication diagnostics, sensitivity builder
│   ├── validation.py      # Match-grouped CV, Leave-One-Tournament-Out (LOTO), probability metrics
│   └── modeling.py        # LogReg (VIF + 95% CI ORs), HistGB, XGBoost, OOF Perm. Importance, TreeSHAP
├── scripts/
│   ├── run_audit.py                # Run 9-match or full 166-match StatsBomb 360 audit
│   ├── build_dataset.py            # Build clean Parquet dataset (+ optional 3x3 sensitivity grid)
│   ├── run_baseline.py             # Run CV, LOTO, leakage ablations, odds ratios, perm. importance
│   └── generate_kaggle_notebook.py # Regenerates both self-contained Kaggle notebooks from src/
└── notebooks/
    ├── 01_statsbomb_360_audit_and_pipeline.ipynb         # Kaggle Notebook 01: Audit & 166-match build
    └── 02_modeling_sensitivity_and_interpretation.ipynb  # Kaggle Notebook 02: Modeling, SHAP & sensitivity
```

## Recommended Workflow on Kaggle (Two-Notebook Pipeline)

Running as two notebooks avoids re-downloading all 166 matches (~10–15 min) whenever you tweak plots, hyperparameters, or interpretation charts.

### Step 1: Run Notebook 01 (Data Audit & 166-Match Enriched Dataset Build)
1. Open [Kaggle Notebooks](https://www.kaggle.com/code) → **New Notebook** → **File → Import Notebook** and upload `notebooks/01_statsbomb_360_audit_and_pipeline.ipynb`.
2. In the right-hand **Settings** sidebar, enable **Internet = ON**.
3. `MATCHES_PER_TOURNAMENT = None` is pre-set for all **166 matches** (or set to `3` for a 1-min smoke test). Click **Save Version → Save & Run All** (~10–15 min) to audit, drop corrupted flipped 360 frames & simultaneous `dt == 0.0` contact rows, engineer both Proposal Section 4.3 baseline and enriched leak-free 360 spatial/pre-event features, and export:
   - `processed/decision_points_main_r5m_w3s_cd2s.parquet` (clean pre-decision dataset)
   - `processed/decision_points_raw_r5m_w3s_cd0s.parquet` (raw reference for ablation)
   - `processed/sensitivity/decision_points_r{3,5,7}m_w{2,3,5}s_cd2s.parquet` (all 9 sensitivity datasets)

### Step 2: Run Notebook 02 (Final-Phase Modeling, Tuning, Recalibration, Lift, Subgroups & 360 Case Studies)
1. Create (or update) your second Kaggle notebook and upload `notebooks/02_modeling_sensitivity_and_interpretation.ipynb`.
2. Click **+ Add Input → Your Work** and attach your already-saved **Notebook 01 v2** output (**no need to re-run Notebook 01!** Notebook 02 automatically locates the Parquet files and cached 360 frames in `/kaggle/input/**`).
3. Enable **Internet = ON** (for `pip install mplsoccer statsbombpy`) and click **Save Version → Save & Run All** (~2–3 min).
4. All Final-Phase tables & plots are saved under `/kaggle/working/outputs/modeling/`:
   - Baseline PDF vs. Enriched 360 CV & LOTO + **match-grouped hyperparameter tuning** leaderboards (`XGBoost` & `HistGB`)
   - **Post-hoc calibration** (`Platt/Sigmoid` & `Isotonic`, verifying balanced Brier recovery)
   - **VIF-pruned Enriched LogReg** (`VIF < 3` before-vs-after audit + 95% CI Odds Ratios)
   - OOF Permutation Importance & TreeSHAP (beeswarm + 2×2 spatial dependence)
   - **Conditional tactical subgroups** & **late-game (`>75'`) interaction test**
   - **Coach-friendly Top-k lift & 10-decile risk gains chart**
   - **3 real StatsBomb 360 freeze-frame case studies** (`mplsoccer` + local SHAP)
   - `mplsoccer` actual vs. predicted vs. residual pitch maps + `3×3` sensitivity heatmaps

## Running Locally

```powershell
# Recreate a clean local virtual environment on your machine
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Run quick 9-match audit (or --all-matches for all 166)
python scripts/run_audit.py --matches-per-tournament 3

# 2. Build clean 166-match dataset + 3x3 sensitivity grid
python scripts/build_dataset.py --build-sensitivity-grid

# 3. Run full modeling, LOTO, leakage ablations, odds ratios & permutation importance
python scripts/run_baseline.py --dataset data/processed/decision_points_main_r5m_w3s_cd2s.parquet

# 4. (If you edit src/) Regenerate both Kaggle notebooks
python scripts/generate_kaggle_notebook.py
```
