"""Build and save the clean labeled decision-point dataset (and optional 3x3 sensitivity grid).

Example usage:
    python scripts/build_dataset.py
    python scripts/build_dataset.py --build-sensitivity-grid
    python scripts/build_dataset.py --defender-radius 5.0 --tackle-window 3.0 --cooldown 2.0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from tqdm.auto import tqdm

from src.config import (
    DEFAULT_CONTEXT_RADIUS_M,
    DEFAULT_COOLDOWN_S,
    DEFAULT_DEFENDER_RADIUS_M,
    DEFAULT_TACKLE_MATCH_RADIUS_M,
    DEFAULT_TACKLE_WINDOW_S,
    SENSITIVITY_DEFENDER_RADII_M,
    SENSITIVITY_TACKLE_WINDOWS_S,
    default_data_dir,
)
from src.data_loader import get_match_catalog, load_match_events_and_frames
from src.features import ExtractionConfig, extract_match_decision_points


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build StatsBomb 360 tackling decision dataset")
    parser.add_argument("--defender-radius", type=float, default=DEFAULT_DEFENDER_RADIUS_M)
    parser.add_argument("--context-radius", type=float, default=DEFAULT_CONTEXT_RADIUS_M)
    parser.add_argument("--tackle-window", type=float, default=DEFAULT_TACKLE_WINDOW_S)
    parser.add_argument("--tackle-match-radius", type=float, default=DEFAULT_TACKLE_MATCH_RADIUS_M)
    parser.add_argument(
        "--cooldown",
        type=float,
        default=DEFAULT_COOLDOWN_S,
        help="Per-(period, possession, carrier) cooldown in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--no-dedup-same-ts",
        action="store_true",
        help="Disable same-timestamp Ball Receipt* + Carry deduplication",
    )
    parser.add_argument(
        "--build-sensitivity-grid",
        action="store_true",
        help="Also build and save all 9 (3x3 radius x window) sensitivity Parquet files",
    )
    parser.add_argument("--include-keepers", action="store_true", help="Include GKs as candidate defenders")
    parser.add_argument("--max-matches", type=int, default=None, help="Optional cap for quick testing")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _build_for_config(catalog: pd.DataFrame, base_dir: Path, cfg: ExtractionConfig, desc: str) -> pd.DataFrame:
    parts: List[pd.DataFrame] = []
    for row in tqdm(catalog.itertuples(index=False), total=len(catalog), desc=desc):
        events, frames = load_match_events_and_frames(int(row.match_id), cache_dir=base_dir)
        meta = {
            "match_id": int(row.match_id),
            "tournament_slug": row.tournament_slug,
            "tournament_name": row.tournament_name,
        }
        dp = extract_match_decision_points(events, frames, match_meta=meta, config=cfg)
        if not dp.empty:
            parts.append(dp)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main() -> None:
    args = parse_args()
    base_dir = args.cache_dir if args.cache_dir is not None else default_data_dir()
    processed_dir = base_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    out_path = (
        args.output
        if args.output is not None
        else processed_dir
        / f"decision_points_main_r{args.defender_radius:g}m_w{args.tackle_window:g}s_cd{args.cooldown:g}s.parquet"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    catalog = get_match_catalog(cache_dir=base_dir)
    if args.max_matches is not None:
        catalog = catalog.head(args.max_matches).reset_index(drop=True)

    cfg = ExtractionConfig(
        defender_radius_m=args.defender_radius,
        context_radius_m=args.context_radius,
        tackle_window_s=args.tackle_window,
        tackle_match_radius_m=args.tackle_match_radius,
        exclude_keepers=not args.include_keepers,
        dedup_same_timestamp=not args.no_dedup_same_ts,
        cooldown_s=args.cooldown,
    )

    dataset = _build_for_config(catalog, base_dir, cfg, desc="Extracting main decision points")
    dataset.to_parquet(out_path, index=False)

    n_pos = int(dataset["label"].sum()) if not dataset.empty else 0
    n_uniq = (
        int(dataset.loc[dataset["label"] == 1, ["match_id", "matched_tackle_index"]].drop_duplicates().shape[0])
        if n_pos > 0
        else 0
    )
    print(f"Saved main dataset to {out_path}")
    print(
        f"Matches: {len(catalog)} | Rows: {len(dataset):,} | "
        f"Positives: {n_pos:,} ({100.0 * dataset['label'].mean():.2f}%) | "
        f"Unique tackles matched: {n_uniq:,} (ratio: {n_pos / max(1, n_uniq):.2f}x)"
    )

    if args.build_sensitivity_grid:
        sens_dir = processed_dir / "sensitivity"
        sens_dir.mkdir(parents=True, exist_ok=True)
        for r_m in SENSITIVITY_DEFENDER_RADII_M:
            for w_s in SENSITIVITY_TACKLE_WINDOWS_S:
                s_cfg = ExtractionConfig(
                    defender_radius_m=r_m,
                    context_radius_m=args.context_radius,
                    tackle_window_s=w_s,
                    tackle_match_radius_m=args.tackle_match_radius,
                    exclude_keepers=not args.include_keepers,
                    dedup_same_timestamp=not args.no_dedup_same_ts,
                    cooldown_s=args.cooldown,
                )
                s_df = _build_for_config(
                    catalog, base_dir, s_cfg, desc=f"Sensitivity r={r_m:g}m, w={w_s:g}s"
                )
                s_path = sens_dir / f"decision_points_r{r_m:g}m_w{w_s:g}s_cd{args.cooldown:g}s.parquet"
                s_df.to_parquet(s_path, index=False)
                print(
                    f"  Saved {s_path.name}: {len(s_df):,} rows, "
                    f"{int(s_df['label'].sum()):,} pos ({100.0 * s_df['label'].mean():.2f}%)"
                )


if __name__ == "__main__":
    main()
