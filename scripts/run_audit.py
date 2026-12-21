"""Run an initial (or full) StatsBomb 360 data audit across Euro 2020, WC 2022, and Euro 2024.

Example usage:
    python scripts/run_audit.py --matches-per-tournament 3
    python scripts/run_audit.py --all-matches
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audit import audit_match_subset
from src.config import DEFAULT_COOLDOWN_S
from src.data_loader import get_match_catalog
from src.features import ExtractionConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="StatsBomb 360 Data Audit")
    parser.add_argument(
        "--matches-per-tournament",
        type=int,
        default=3,
        help="Number of matches to sample per tournament (ignored if --all-matches is set).",
    )
    parser.add_argument(
        "--all-matches",
        action="store_true",
        help="Audit all 166 matches instead of a stratified sample.",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=DEFAULT_COOLDOWN_S,
        help="Per-(period, possession, carrier) cooldown in seconds (default: 2.0).",
    )
    parser.add_argument(
        "--no-dedup-same-ts",
        action="store_true",
        help="Disable collapsing simultaneous Ball Receipt* + Carry events.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional directory for caching StatsBomb Parquet files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "audit",
        help="Directory to save audit summary tables.",
    )
    parser.add_argument(
        "--skip-sensitivity",
        action="store_true",
        help="Skip the distance x time-window sensitivity grid.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Fetching Match Catalog (Euro 2020, WC 2022, Euro 2024) ===")
    catalog = get_match_catalog(cache_dir=args.cache_dir)
    cat_summary = (
        catalog.groupby(["tournament_slug", "tournament_name", "competition_id", "season_id"])
        .size()
        .reset_index(name="n_matches")
    )
    print(cat_summary.to_string(index=False))
    print(f"Total matches in catalog: {len(catalog)}\n")

    n_per = None if args.all_matches else args.matches_per_tournament
    mode_label = f"ALL {len(catalog)} matches" if n_per is None else f"{n_per} matches per tournament"
    print(f"=== 2. Running StatsBomb 360 Audit ({mode_label}) ===")

    cfg = ExtractionConfig(
        cooldown_s=args.cooldown,
        dedup_same_timestamp=not args.no_dedup_same_ts,
    )
    results = audit_match_subset(
        catalog=catalog,
        matches_per_tournament=n_per,
        cache_dir=args.cache_dir,
        extraction_config=cfg,
        run_sensitivity=not args.skip_sensitivity,
    )

    ms = results["match_summary"]
    cov = results["event_coverage"]
    duels = results["duel_types"]
    actor = results["actor_alignment"]
    cleaning = results["cleaning_diagnostics"]
    overlap = results["overlap_summary"]
    leak_diag = results["leakage_diagnostics"]
    dp = results["decision_points"]
    sens = results["sensitivity_grid"]

    print("\n--- 360 Availability & Deduplication Summary ---")
    print(f"Matches audited: {len(ms)} | With 360 frames: {int(ms['has_360'].sum())}/{len(ms)}")
    print(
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
        ]
        .sum()
        .to_string()
    )

    print("\n--- Data-Cleaning Funnel ---")
    print(json.dumps(cleaning, indent=2))

    print("\n--- Event Type Coverage with 360 Freeze Frames ---")
    print(cov.to_string(index=False, float_format=lambda x: f"{x:.1f}%"))

    print("\n--- Duel Types Breakdown ---")
    print(duels.to_string())

    print("\n--- Event Location vs 360 Actor Location Alignment (raw) ---")
    print(json.dumps(actor, indent=2))

    if not overlap.empty:
        tot_bc = overlap["n_bc_360"].sum()
        print("\n--- Rapid Consecutive Ball-Carrier Events (Same Possession) ---")
        print(f"Total ball-carrier 360 events: {tot_bc}")
        for col in ["same_ts", "within_1s", "within_2s", "within_3s"]:
            c = int(overlap[col].sum())
            print(f"  {col}: {c} ({100.0 * c / tot_bc:.1f}%)")

    if not leak_diag.empty:
        print("\n--- Post-Cleaning Verification (0 flipped frames & 0 dt==0.0 contact rows) ---")
        print(leak_diag.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    if not dp.empty:
        print(f"\n--- Clean Pre-Decision Dataset (r <= 5m, 0 < dt <= 3s, cd={cfg.cooldown_s:g}s) ---")
        print(f"Rows: {len(dp):,} | Positives: {int(dp['label'].sum()):,} ({100.0 * dp['label'].mean():.2f}%)")
        n_uniq_all = int(
            dp.loc[dp["label"] == 1, ["match_id", "matched_tackle_index"]].drop_duplicates().shape[0]
        )
        print(
            f"Unique tackles matched: {n_uniq_all:,} | "
            f"Duplication ratio: {dp['label'].sum() / max(1, n_uniq_all):.2f}x"
        )

    if not sens.empty:
        print("\n--- Sensitivity Grid (Defender Radius x Tackle Time Window) ---")
        print(sens.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # Save audit tables
    cat_summary.to_csv(args.output_dir / "catalog_summary.csv", index=False)
    ms.to_csv(args.output_dir / "match_summary.csv", index=False)
    cov.to_csv(args.output_dir / "event_coverage.csv", index=False)
    if not leak_diag.empty:
        leak_diag.to_csv(args.output_dir / "leakage_diagnostics.csv", index=False)
    if not sens.empty:
        sens.to_csv(args.output_dir / "sensitivity_grid.csv", index=False)
    with open(args.output_dir / "actor_alignment.json", "w", encoding="utf-8") as f:
        json.dump(actor, f, indent=2)
    with open(args.output_dir / "cleaning_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(cleaning, f, indent=2)

    print(f"\nSaved audit tables to: {args.output_dir}")


if __name__ == "__main__":
    main()
