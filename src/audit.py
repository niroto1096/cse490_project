"""Comprehensive StatsBomb 360 data audit and sensitivity dataset builder.

Checks:
  1. Match catalog counts across Euro 2020, WC 2022, Euro 2024
  2. 360 freeze-frame availability and coverage by event type
  3. Exact schema validation (Ball Receipt*, Duel/Tackle, Carry, Dribble, Foul Committed)
  4. Actor location alignment (event location vs 360 actor location) + dropped flipped-frame counts
  5. Data-cleaning funnel: incomplete receipts, corrupted flipped frames, simultaneous dt==0.0
     contact events, same-timestamp deduplication, and per-carrier cooldown
  6. Tackle double-counting check: raw (cd=0s) vs clean pre-decision dataset (cd=2s)
  7. Decision-point volume & positive-class base rate across the 3x3 sensitivity grid
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .config import (
    BALL_CARRIER_EVENTS,
    SENSITIVITY_DEFENDER_RADII_M,
    SENSITIVITY_TACKLE_WINDOWS_S,
    VALID_PERIODS,
    YARDS_TO_METRES,
)
from .data_loader import load_match_events_and_frames
from .features import (
    ExtractionConfig,
    _extract_xy_yards,
    extract_match_decision_points,
    parse_timestamp_seconds,
)


def audit_match_subset(
    catalog: pd.DataFrame,
    matches_per_tournament: Optional[int] = None,
    cache_dir: Optional[Path] = None,
    random_state: int = 42,
    extraction_config: ExtractionConfig = ExtractionConfig(),
    run_sensitivity: bool = True,
    save_sensitivity_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Run a thorough StatsBomb 360 data audit on a subset or all matches."""
    if matches_per_tournament is not None:
        sampled = pd.concat(
            [
                g.sample(n=min(len(g), matches_per_tournament), random_state=random_state)
                for _, g in catalog.groupby("tournament_slug", sort=True)
            ],
            ignore_index=True,
        )
    else:
        sampled = catalog.copy()

    # Raw reference config (no same-ts dedup, no cooldown; still drops corrupted flipped frames & dt==0 contact)
    raw_cfg = ExtractionConfig(
        defender_radius_m=extraction_config.defender_radius_m,
        context_radius_m=extraction_config.context_radius_m,
        tackle_window_s=extraction_config.tackle_window_s,
        tackle_match_radius_m=extraction_config.tackle_match_radius_m,
        exclude_keepers=extraction_config.exclude_keepers,
        exclude_incomplete_receipts=extraction_config.exclude_incomplete_receipts,
        drop_flipped_frames=extraction_config.drop_flipped_frames,
        exclude_simultaneous_tackles=extraction_config.exclude_simultaneous_tackles,
        ball_carrier_events=extraction_config.ball_carrier_events,
        dedup_same_timestamp=False,
        cooldown_s=0.0,
    )

    match_summaries: List[Dict] = []
    event_type_counts: Dict[str, int] = {}
    event_type_with_360: Dict[str, int] = {}
    duel_type_counts: Dict[str, int] = {}
    actor_diffs_m: List[float] = []
    overlap_stats: List[Dict] = []
    cleaning_diag: Dict[str, int] = {}
    main_dp_frames: List[pd.DataFrame] = []
    raw_dp_frames: List[pd.DataFrame] = []

    # Cache loaded (events, frames, meta) in memory for sensitivity grid if subset is small
    loaded_cache: List[Tuple[pd.DataFrame, pd.DataFrame, Dict]] = []

    for row in tqdm(sampled.itertuples(index=False), total=len(sampled), desc="Auditing matches"):
        mid = int(row.match_id)
        meta = {
            "match_id": mid,
            "tournament_slug": row.tournament_slug,
            "tournament_name": row.tournament_name,
        }
        events, frames = load_match_events_and_frames(mid, cache_dir=cache_dir)
        ev_valid = events[events["period"].isin(VALID_PERIODS)].copy()

        has_frames = not frames.empty
        frame_ids = set(frames["id"].unique()) if has_frames else set()

        # Event-type & 360 coverage counts
        for etype, cnt in ev_valid["type"].value_counts().items():
            event_type_counts[etype] = event_type_counts.get(etype, 0) + int(cnt)
        if frame_ids:
            for etype, cnt in ev_valid[ev_valid["id"].isin(frame_ids)]["type"].value_counts().items():
                event_type_with_360[etype] = event_type_with_360.get(etype, 0) + int(cnt)

        # Duel breakdown
        if "duel_type" in ev_valid.columns:
            duels = ev_valid[ev_valid["type"] == "Duel"]
            for dtype, cnt in duels["duel_type"].fillna("MISSING").value_counts().items():
                duel_type_counts[str(dtype)] = duel_type_counts.get(str(dtype), 0) + int(cnt)
            n_tackles = int((duels["duel_type"] == "Tackle").sum())
        else:
            n_tackles = 0

        # Verify raw actor coordinate alignment between events and 360 freeze frames
        if has_frames and "actor" in frames.columns:
            actors = frames[frames["actor"].astype(bool)][["id", "location"]].drop_duplicates("id")
            bc = ev_valid[ev_valid["type"].isin(BALL_CARRIER_EVENTS)][["id", "location"]]
            merged = bc.merge(actors, on="id", suffixes=("_ev", "_ff"))
            for r in merged.itertuples(index=False):
                x1, y1 = _extract_xy_yards(r.location_ev)
                x2, y2 = _extract_xy_yards(r.location_ff)
                if not (np.isnan(x1) or np.isnan(x2)):
                    actor_diffs_m.append(float(np.hypot(x1 - x2, y1 - y2) * YARDS_TO_METRES))

        # Check overlapping / rapid-fire ball-carrier events within same possession
        bc_ev = ev_valid[ev_valid["type"].isin(BALL_CARRIER_EVENTS) & ev_valid["id"].isin(frame_ids)].copy()
        if not bc_ev.empty:
            bc_ev = bc_ev.sort_values("index")
            bc_ev["period_sec"] = parse_timestamp_seconds(bc_ev["timestamp"])
            bc_ev["dt_prev_same_poss"] = bc_ev.groupby(["period", "possession"])["period_sec"].diff()
            overlap_stats.append(
                {
                    "match_id": mid,
                    "n_bc_360": len(bc_ev),
                    "same_ts": int((bc_ev["dt_prev_same_poss"] == 0.0).sum()),
                    "within_1s": int((bc_ev["dt_prev_same_poss"] <= 1.0).sum()),
                    "within_2s": int((bc_ev["dt_prev_same_poss"] <= 2.0).sum()),
                    "within_3s": int((bc_ev["dt_prev_same_poss"] <= 3.0).sum()),
                }
            )

        # Extract main (clean pre-decision, deduplicated) and raw (cd=0s) decision points
        dp = extract_match_decision_points(
            events, frames, match_meta=meta, config=extraction_config, diagnostics=cleaning_diag
        )
        dp_raw = extract_match_decision_points(events, frames, match_meta=meta, config=raw_cfg)
        main_dp_frames.append(dp)
        raw_dp_frames.append(dp_raw)

        n_pos = int(dp["label"].sum()) if not dp.empty else 0
        n_uniq_tackles = (
            int(dp.loc[dp["label"] == 1, "matched_tackle_index"].nunique())
            if not dp.empty and n_pos > 0
            else 0
        )
        n_pos_raw = int(dp_raw["label"].sum()) if not dp_raw.empty else 0
        n_uniq_tackles_raw = (
            int(dp_raw.loc[dp_raw["label"] == 1, "matched_tackle_index"].nunique())
            if not dp_raw.empty and n_pos_raw > 0
            else 0
        )

        match_summaries.append(
            {
                "match_id": mid,
                "tournament_slug": row.tournament_slug,
                "n_events": len(ev_valid),
                "has_360": has_frames,
                "n_360_events": len(frame_ids),
                "n_tackles": n_tackles,
                "n_dp_raw": len(dp_raw),
                "n_pos_raw": n_pos_raw,
                "n_unique_tackles_raw": n_uniq_tackles_raw,
                "n_decision_points": len(dp),
                "n_positive_labels": n_pos,
                "n_unique_tackles_matched": n_uniq_tackles,
            }
        )

        if run_sensitivity and len(sampled) <= 40:
            loaded_cache.append((events, frames, meta))

    match_summary_df = pd.DataFrame(match_summaries)
    dp_all = pd.concat(main_dp_frames, ignore_index=True) if main_dp_frames else pd.DataFrame()
    dp_raw_all = pd.concat(raw_dp_frames, ignore_index=True) if raw_dp_frames else pd.DataFrame()

    # Build event coverage table for key events
    key_events = [
        "Carry",
        "Dribble",
        "Ball Receipt*",
        "Pass",
        "Duel",
        "Pressure",
        "Foul Committed",
        "Interception",
        "Dispossessed",
        "Shot",
    ]
    coverage_rows = []
    for et in key_events:
        tot = event_type_counts.get(et, 0)
        w360 = event_type_with_360.get(et, 0)
        coverage_rows.append(
            {
                "event_type": et,
                "total_events": tot,
                "with_360": w360,
                "pct_360": (100.0 * w360 / tot) if tot > 0 else 0.0,
            }
        )
    coverage_df = pd.DataFrame(coverage_rows)

    # Sensitivity grid (distance threshold x time window) using clean pre-decision settings
    sensitivity_rows = []
    if run_sensitivity:
        if save_sensitivity_dir is not None:
            Path(save_sensitivity_dir).mkdir(parents=True, exist_ok=True)
        for r_m in SENSITIVITY_DEFENDER_RADII_M:
            for w_s in SENSITIVITY_TACKLE_WINDOWS_S:
                cfg = ExtractionConfig(
                    defender_radius_m=r_m,
                    context_radius_m=extraction_config.context_radius_m,
                    tackle_window_s=w_s,
                    tackle_match_radius_m=extraction_config.tackle_match_radius_m,
                    exclude_keepers=extraction_config.exclude_keepers,
                    exclude_incomplete_receipts=extraction_config.exclude_incomplete_receipts,
                    drop_flipped_frames=extraction_config.drop_flipped_frames,
                    exclude_simultaneous_tackles=extraction_config.exclude_simultaneous_tackles,
                    ball_carrier_events=extraction_config.ball_carrier_events,
                    dedup_same_timestamp=extraction_config.dedup_same_timestamp,
                    cooldown_s=extraction_config.cooldown_s,
                )
                parts = []
                if loaded_cache:
                    for ev_i, fr_i, meta_i in loaded_cache:
                        parts.append(extract_match_decision_points(ev_i, fr_i, match_meta=meta_i, config=cfg))
                else:
                    for row in sampled.itertuples(index=False):
                        ev_i, fr_i = load_match_events_and_frames(int(row.match_id), cache_dir=cache_dir)
                        meta_i = {
                            "match_id": int(row.match_id),
                            "tournament_slug": row.tournament_slug,
                            "tournament_name": row.tournament_name,
                        }
                        parts.append(extract_match_decision_points(ev_i, fr_i, match_meta=meta_i, config=cfg))
                sens_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
                if save_sensitivity_dir is not None and not sens_df.empty:
                    out_p = Path(save_sensitivity_dir) / (
                        f"decision_points_r{r_m:g}m_w{w_s:g}s_cd{extraction_config.cooldown_s:g}s.parquet"
                    )
                    sens_df.to_parquet(out_p, index=False)

                n_rows = len(sens_df)
                n_pos = int(sens_df["label"].sum()) if n_rows > 0 else 0
                n_uniq = (
                    int(
                        sens_df.loc[sens_df["label"] == 1, ["match_id", "matched_tackle_index"]]
                        .drop_duplicates()
                        .shape[0]
                    )
                    if n_pos > 0
                    else 0
                )
                sensitivity_rows.append(
                    {
                        "defender_radius_m": r_m,
                        "tackle_window_s": w_s,
                        "cooldown_s": extraction_config.cooldown_s,
                        "n_decision_points": n_rows,
                        "n_positive_rows": n_pos,
                        "n_unique_tackles": n_uniq,
                        "duplication_ratio": (n_pos / n_uniq) if n_uniq > 0 else np.nan,
                        "tackle_rate_pct": (100.0 * n_pos / n_rows) if n_rows > 0 else 0.0,
                    }
                )
    sensitivity_df = pd.DataFrame(sensitivity_rows)

    overlap_df = pd.DataFrame(overlap_stats)
    actor_diff_summary = {
        "n_checked": len(actor_diffs_m),
        "median_diff_m": float(np.median(actor_diffs_m)) if actor_diffs_m else np.nan,
        "p95_diff_m": float(np.percentile(actor_diffs_m, 95)) if actor_diffs_m else np.nan,
        "max_diff_m": float(np.max(actor_diffs_m)) if actor_diffs_m else np.nan,
        "n_gt_5m": int(np.sum(np.asarray(actor_diffs_m) > 5.0)) if actor_diffs_m else 0,
    }

    # Event-type & dt == 0.0 diagnostic table (verifies 0% simultaneous contact & 0 flipped frames remain)
    if not dp_all.empty:
        leakage_diag = (
            dp_all.groupby("event_type")
            .agg(
                n_rows=("label", "count"),
                n_positives=("label", "sum"),
                tackle_rate_pct=("label", lambda s: 100.0 * s.mean()),
                n_dt_zero=("time_to_tackle_s", lambda s: int((s == 0.0).sum())),
                n_flipped_frames=("frame_was_flipped", "sum"),
            )
            .reset_index()
        )
        leakage_diag["pct_pos_at_dt_zero"] = np.where(
            leakage_diag["n_positives"] > 0,
            100.0 * leakage_diag["n_dt_zero"] / leakage_diag["n_positives"],
            0.0,
        )
    else:
        leakage_diag = pd.DataFrame()

    return {
        "catalog_summary": catalog.groupby(["tournament_slug", "tournament_name"]).size().reset_index(name="matches"),
        "match_summary": match_summary_df,
        "event_coverage": coverage_df,
        "duel_types": pd.Series(duel_type_counts).sort_values(ascending=False),
        "actor_alignment": actor_diff_summary,
        "cleaning_diagnostics": cleaning_diag,
        "overlap_summary": overlap_df,
        "leakage_diagnostics": leakage_diag,
        "decision_points": dp_all,
        "decision_points_raw": dp_raw_all,
        "sensitivity_grid": sensitivity_df,
    }
