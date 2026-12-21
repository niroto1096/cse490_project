"""Decision-point extraction, coordinate alignment, feature engineering, and labeling.

All spatial coordinates are converted from StatsBomb yards (120 x 80) to metres
(109.728 x 73.152) in the ball carrier's attacking frame of reference, where the
defender's own goal is at (109.728, 36.576).

Key domain & data-hygiene safeguards (verified on all 166 StatsBomb 360 matches):
  1. Excludes incomplete Ball Receipt* events (attacker never received the ball).
  2. Drops corrupted inverted 360 freeze frames (drop_flipped_frames=True): in StatsBomb 360,
     simultaneous opposing Duel/Dribble events can store the freeze frame from the defending
     event's perspective with both coordinates AND teammate flags inverted, which otherwise
     causes the ball carrier to be misidentified as a defender at ~0.15 m distance.
  3. Excludes simultaneous dt == 0.0 tackle-contact events (exclude_simultaneous_tackles=True)
     so every label=1 is a strictly future tackle (0 < dt <= tackle_window_s) and every label=0
     is genuinely not being tackled at t=0 or within the window.
  4. Collapses simultaneous Ball Receipt* + Carry events and applies a per-carrier cooldown
     inside each possession (using an internal anonymous key that is never exported).
  5. Engineers BOTH Proposal Section 4.3 baseline features AND leak-free enriched 360 spatial
     & pre-event transition features (touchline distance, 2nd-defender cover, defender-goal
     cosine angle, showing-outside indicator, nearest passing outlet, prior-event ball speed
     and forward progression, possession elapsed time, and play pattern).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import (
    BALL_CARRIER_EVENTS,
    DEFAULT_CONTEXT_RADIUS_M,
    DEFAULT_COOLDOWN_S,
    DEFAULT_DEDUP_SAME_TIMESTAMP,
    DEFAULT_DEFENDER_RADIUS_M,
    DEFAULT_DROP_FLIPPED_FRAMES,
    DEFAULT_EXCLUDE_KEEPERS,
    DEFAULT_EXCLUDE_SIMULTANEOUS_TACKLES,
    DEFAULT_TACKLE_MATCH_RADIUS_M,
    DEFAULT_TACKLE_WINDOW_S,
    DEFENDER_GOAL_X_METRES,
    DEFENDER_GOAL_Y_METRES,
    PITCH_LENGTH_METRES,
    PITCH_LENGTH_YARDS,
    PITCH_WIDTH_METRES,
    PITCH_WIDTH_YARDS,
    VALID_PERIODS,
    YARDS_TO_METRES,
)

# Priority when collapsing simultaneous ball-carrier events at the exact same timestamp:
# Carry > Dribble > Ball Receipt* (Carry preserves carry_end_location and avoids shifting toward Dribble)
_EVENT_TYPE_PRIORITY: Dict[str, int] = {
    "Carry": 0,
    "Dribble": 1,
    "Ball Receipt*": 2,
}

# Clean cap (metres) when a 2nd defender or attacking passing option is not visible in the 360 frame
_MISSING_PLAYER_DIST_CAP_M: float = 25.0


@dataclass(frozen=True)
class ExtractionConfig:
    """Configurable thresholds for decision-point selection and sensitivity analysis."""

    defender_radius_m: float = DEFAULT_DEFENDER_RADIUS_M
    context_radius_m: float = DEFAULT_CONTEXT_RADIUS_M
    tackle_window_s: float = DEFAULT_TACKLE_WINDOW_S
    tackle_match_radius_m: float = DEFAULT_TACKLE_MATCH_RADIUS_M
    exclude_keepers: bool = DEFAULT_EXCLUDE_KEEPERS
    exclude_incomplete_receipts: bool = True
    drop_flipped_frames: bool = DEFAULT_DROP_FLIPPED_FRAMES
    exclude_simultaneous_tackles: bool = DEFAULT_EXCLUDE_SIMULTANEOUS_TACKLES
    ball_carrier_events: Tuple[str, ...] = BALL_CARRIER_EVENTS
    dedup_same_timestamp: bool = DEFAULT_DEDUP_SAME_TIMESTAMP
    cooldown_s: float = DEFAULT_COOLDOWN_S


def parse_timestamp_seconds(ts: pd.Series) -> np.ndarray:
    """Convert StatsBomb 'HH:MM:SS.mmm' timestamps to float seconds within a period."""
    td = pd.to_timedelta(ts.astype(str), errors="coerce")
    return td.dt.total_seconds().to_numpy(dtype=float)


def _extract_xy_yards(loc) -> Tuple[float, float]:
    """Safely extract (x, y) floats from a StatsBomb location list/array."""
    if loc is None or (isinstance(loc, float) and np.isnan(loc)):
        return np.nan, np.nan
    try:
        if len(loc) >= 2:
            return float(loc[0]), float(loc[1])
    except TypeError:
        pass
    return np.nan, np.nan


def _series_to_xy_arrays(series: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a Series of [x, y] lists/arrays into two float64 NumPy arrays."""
    n = len(series)
    xs = np.full(n, np.nan, dtype=float)
    ys = np.full(n, np.nan, dtype=float)
    for i, loc in enumerate(series):
        if loc is None or (isinstance(loc, float) and np.isnan(loc)):
            continue
        try:
            if len(loc) >= 2:
                xs[i] = float(loc[0])
                ys[i] = float(loc[1])
        except TypeError:
            continue
    return xs, ys


def compute_pre_event_scores(events: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly pre-event scores for each team in event index order.

    Counts:
      - Open-play / set-piece goals: type == 'Shot' and shot_outcome == 'Goal'
      - Own goals: type == 'Own Goal For' (avoids double-counting 'Own Goal Against')
    Excludes penalty shootouts (period == 5).
    """
    ev = events.sort_values("index").reset_index(drop=True)
    teams = [t for t in ev["team"].dropna().unique()]
    score_map: Dict[str, int] = {t: 0 for t in teams}

    shot_outcome = ev["shot_outcome"] if "shot_outcome" in ev.columns else pd.Series([None] * len(ev))
    ev_types = ev["type"].to_numpy()
    ev_teams = ev["team"].to_numpy()
    ev_periods = ev["period"].to_numpy()
    ev_shot_out = shot_outcome.to_numpy()

    acting_scores = np.zeros(len(ev), dtype=int)
    opp_scores = np.zeros(len(ev), dtype=int)
    valid_period_set = set(VALID_PERIODS)

    for i in range(len(ev)):
        team = ev_teams[i]
        period = ev_periods[i]
        if team in score_map:
            acting_scores[i] = score_map[team]
            opp_scores[i] = sum(v for k, v in score_map.items() if k != team)

        if period in valid_period_set and team in score_map:
            if (ev_types[i] == "Shot" and ev_shot_out[i] == "Goal") or (
                ev_types[i] == "Own Goal For"
            ):
                score_map[team] += 1

    return pd.DataFrame(
        {
            "id": ev["id"].to_numpy(),
            "attacking_team_score": acting_scores,
            "defending_team_score": opp_scores,
            "score_diff_defending": opp_scores - acting_scores,
        }
    )


def compute_pre_event_possession_context(ev: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly pre-event possession kinematics for each event in index order.

    Uses only earlier events (strictly smaller timestamp, same period & possession & attacking team)
    to avoid any same-timestamp or future leakage:
      - possession_elapsed_s: seconds since the first event of the current possession
      - prev_event_dt_s: seconds since the prior attacking-team event with a location
      - prev_ball_dx_m: forward ball progression (m) since that prior event
      - prev_ball_speed_mps: approximate ball progression speed (m/s), clipped to [0, 30]
    """
    n = len(ev)
    xs_yd, ys_yd = _series_to_xy_arrays(ev["location"])
    xs_m = xs_yd * YARDS_TO_METRES
    ys_m = ys_yd * YARDS_TO_METRES
    periods = ev["period"].to_numpy(dtype=int)
    poss = ev["possession"].to_numpy(dtype=int)
    teams = ev["team"].astype(str).to_numpy()
    psec = ev["period_sec"].to_numpy(dtype=float)

    poss_elapsed = np.zeros(n, dtype=float)
    prev_dt = np.full(n, 10.0, dtype=float)
    prev_dx = np.zeros(n, dtype=float)
    prev_speed = np.zeros(n, dtype=float)

    poss_start_t: Dict[Tuple[int, int], float] = {}
    # Store last strictly earlier located event per (period, possession, team)
    last_ev: Dict[Tuple[int, int, str], Tuple[float, float, float]] = {}
    # Also keep previous distinct-timestamp event so simultaneous Ball Receipt* + Carry share the same prior event
    prev_distinct_ev: Dict[Tuple[int, int, str], Tuple[float, float, float]] = {}

    for i in range(n):
        t_i = psec[i]
        if np.isnan(t_i):
            continue
        pk = (int(periods[i]), int(poss[i]))
        if pk not in poss_start_t:
            poss_start_t[pk] = t_i
        poss_elapsed[i] = max(0.0, min(120.0, t_i - poss_start_t[pk]))

        tk = (int(periods[i]), int(poss[i]), teams[i])
        x_i, y_i = xs_m[i], ys_m[i]

        ref = last_ev.get(tk)
        if ref is not None and ref[0] == t_i:
            ref = prev_distinct_ev.get(tk)

        if ref is not None and not (np.isnan(x_i) or np.isnan(y_i)):
            dt_val = t_i - ref[0]
            if dt_val > 0.0:
                dx_val = x_i - ref[1]
                dist_val = float(np.hypot(dx_val, y_i - ref[2]))
                prev_dt[i] = min(10.0, dt_val)
                prev_dx[i] = float(np.clip(dx_val, -50.0, 50.0))
                prev_speed[i] = float(np.clip(dist_val / max(dt_val, 0.25), 0.0, 30.0))

        if not (np.isnan(x_i) or np.isnan(y_i)):
            cur_last = last_ev.get(tk)
            if cur_last is not None and cur_last[0] < t_i:
                prev_distinct_ev[tk] = cur_last
            last_ev[tk] = (t_i, x_i, y_i)

    return pd.DataFrame(
        {
            "id": ev["id"].to_numpy(),
            "possession_elapsed_s": poss_elapsed,
            "prev_event_dt_s": prev_dt,
            "prev_ball_dx_m": prev_dx,
            "prev_ball_speed_mps": prev_speed,
        }
    )


def assign_pitch_zone(x_yd: float, y_yd: float) -> str:
    """Assign a 9-zone tactical label (thirds x vertical lanes) in carrier's frame.

    x_yd in [0, 120] attacks toward defender's goal at x=120:
      - x < 40:  carrier_def_third  (defender's attacking third / high press)
      - 40..80:  middle_third
      - x >= 80: carrier_att_third  (defender's defensive third)
    y_yd in [0, 80]:
      - y < 18:  left_wide
      - 18..62:  central
      - y >= 62: right_wide
    """
    if np.isnan(x_yd) or np.isnan(y_yd):
        return "unknown"

    if x_yd < 40.0:
        third = "carrier_def_third"
    elif x_yd < 80.0:
        third = "middle_third"
    else:
        third = "carrier_att_third"

    if y_yd < 18.0:
        lane = "left_wide"
    elif y_yd <= 62.0:
        lane = "central"
    else:
        lane = "right_wide"

    return f"{third}__{lane}"


def _normalize_play_pattern(val) -> str:
    """Group rare StatsBomb play_pattern values cleanly into stable tactical categories."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "Other"
    s = str(val)
    keep = {
        "Regular Play",
        "From Throw In",
        "From Free Kick",
        "From Goal Kick",
        "From Counter",
        "From Corner",
        "From Keeper",
    }
    return s if s in keep else "Other"


def _index_freeze_frames(
    frames: pd.DataFrame,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Index freeze frames into event_id -> (fx_m, fy_m, teammate, actor, keeper) NumPy tuples."""
    fx_yd, fy_yd = _series_to_xy_arrays(frames["location"])
    valid = ~(np.isnan(fx_yd) | np.isnan(fy_yd))
    if not np.any(valid):
        return {}

    ids = frames["id"].to_numpy()[valid]
    fx_m = fx_yd[valid] * YARDS_TO_METRES
    fy_m = fy_yd[valid] * YARDS_TO_METRES
    teammate = frames["teammate"].to_numpy()[valid].astype(bool)
    actor = (
        frames["actor"].to_numpy()[valid].astype(bool)
        if "actor" in frames.columns
        else np.zeros(len(ids), dtype=bool)
    )
    keeper = (
        frames["keeper"].to_numpy()[valid].astype(bool)
        if "keeper" in frames.columns
        else np.zeros(len(ids), dtype=bool)
    )

    order = np.argsort(ids, kind="mergesort")
    ids_s = ids[order]
    fx_s = fx_m[order]
    fy_s = fy_m[order]
    tm_s = teammate[order]
    ac_s = actor[order]
    kp_s = keeper[order]

    uniq_ids, start_idx = np.unique(ids_s, return_index=True)
    end_idx = np.append(start_idx[1:], len(ids_s))

    frame_map: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for eid, s, e in zip(uniq_ids, start_idx, end_idx):
        frame_map[eid] = (fx_s[s:e], fy_s[s:e], tm_s[s:e], ac_s[s:e], kp_s[s:e])
    return frame_map


def _resolve_carrier_keys(candidates: pd.DataFrame) -> np.ndarray:
    """Create anonymous internal carrier keys (never exported) for per-carrier deduplication."""
    if "player_id" in candidates.columns:
        return candidates["player_id"].fillna(-1).astype(str).to_numpy()
    if "player" in candidates.columns:
        return candidates["player"].fillna("UNKNOWN").astype(str).to_numpy()
    return np.full(len(candidates), "UNKNOWN", dtype=object)


def _deduplicate_same_timestamp(candidates: pd.DataFrame) -> pd.DataFrame:
    """Collapse simultaneous ball-carrier events (e.g., Ball Receipt* + Carry at same timestamp).

    Prefers Carry > Dribble > Ball Receipt* when the same carrier has multiple events
    at the exact same (period, possession, period_sec).
    """
    if candidates.empty:
        return candidates
    work = candidates.copy()
    work["_carrier_key"] = _resolve_carrier_keys(work)
    work["_type_prio"] = work["type"].map(_EVENT_TYPE_PRIORITY).fillna(99).astype(int)
    work = work.sort_values(["period", "possession", "period_sec", "_type_prio", "index"])
    work = work.drop_duplicates(
        subset=["period", "possession", "_carrier_key", "period_sec"], keep="first"
    )
    work = work.sort_values("index").drop(columns=["_carrier_key", "_type_prio"]).reset_index(drop=True)
    return work


def extract_match_decision_points(
    events: pd.DataFrame,
    frames: pd.DataFrame,
    match_meta: Optional[Dict] = None,
    config: ExtractionConfig = ExtractionConfig(),
    diagnostics: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    """Build labeled decision points and baseline + enriched 360 features for a single match.

    If a `diagnostics` dict is passed, accumulates exact filtering counts (dropped flipped
    frames, excluded simultaneous dt==0.0 tackles, etc.) for data-hygiene auditing.
    """
    if events.empty or frames.empty:
        return pd.DataFrame()

    ev = events[events["period"].isin(VALID_PERIODS)].copy()
    if ev.empty:
        return pd.DataFrame()

    ev = ev.sort_values("index").reset_index(drop=True)
    ev["period_sec"] = parse_timestamp_seconds(ev["timestamp"])

    # Pre-event score & possession kinematics (strictly no future leakage)
    scores_df = compute_pre_event_scores(events)
    ev = ev.merge(scores_df, on="id", how="left")
    poss_ctx_df = compute_pre_event_possession_context(ev)
    ev = ev.merge(poss_ctx_df, on="id", how="left")

    # Identify defending tackle duels across the match and store as NumPy arrays per (period, team)
    tackle_groups: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    if "duel_type" in ev.columns:
        tackles = ev[(ev["type"] == "Duel") & (ev["duel_type"] == "Tackle")]
        if not tackles.empty:
            tx_yd, ty_yd = _series_to_xy_arrays(tackles["location"])
            # Flip tackle coordinates into the OPPONENT'S (ball carrier's) attacking frame
            tx_m = (PITCH_LENGTH_YARDS - tx_yd) * YARDS_TO_METRES
            ty_m = (PITCH_WIDTH_YARDS - ty_yd) * YARDS_TO_METRES
            t_sec = tackles["period_sec"].to_numpy(dtype=float)
            t_idx = tackles["index"].to_numpy(dtype=int)
            t_per = tackles["period"].to_numpy(dtype=int)
            t_team = tackles["team"].astype(str).to_numpy()
            valid_t = ~(np.isnan(tx_m) | np.isnan(ty_m) | np.isnan(t_sec))
            if np.any(valid_t):
                for per in np.unique(t_per[valid_t]):
                    for tm in np.unique(t_team[valid_t]):
                        m = valid_t & (t_per == per) & (t_team == tm)
                        if np.any(m):
                            tackle_groups[(int(per), str(tm))] = (
                                t_sec[m],
                                t_idx[m],
                                tx_m[m],
                                ty_m[m],
                            )

    frame_map = _index_freeze_frames(frames)
    if not frame_map:
        return pd.DataFrame()

    # Filter candidate ball-carrier events that have a freeze frame
    cand_mask = ev["type"].isin(config.ball_carrier_events) & ev["id"].isin(frame_map)
    if config.exclude_incomplete_receipts and "ball_receipt_outcome" in ev.columns:
        incomplete_br = (ev["type"] == "Ball Receipt*") & (ev["ball_receipt_outcome"] == "Incomplete")
        if diagnostics is not None:
            diagnostics["n_excluded_incomplete_receipts"] = (
                diagnostics.get("n_excluded_incomplete_receipts", 0)
                + int((cand_mask & incomplete_br).sum())
            )
        cand_mask = cand_mask & (~incomplete_br)
    candidates = ev[cand_mask].reset_index(drop=True)
    if candidates.empty:
        return pd.DataFrame()

    if config.dedup_same_timestamp:
        before_dedup = len(candidates)
        candidates = _deduplicate_same_timestamp(candidates)
        if diagnostics is not None:
            diagnostics["n_collapsed_same_ts"] = diagnostics.get("n_collapsed_same_ts", 0) + (
                before_dedup - len(candidates)
            )

    match_teams = [str(t) for t in ev["team"].dropna().unique()]
    opp_team_map = {t: next((o for o in match_teams if o != t), None) for t in match_teams}

    # Pre-extract candidate columns to NumPy arrays for fast iteration
    c_x_yd, c_y_yd = _series_to_xy_arrays(candidates["location"])
    if "carry_end_location" in candidates.columns:
        ce_x_yd, ce_y_yd = _series_to_xy_arrays(candidates["carry_end_location"])
    else:
        ce_x_yd = np.full(len(candidates), np.nan)
        ce_y_yd = np.full(len(candidates), np.nan)

    c_ids = candidates["id"].to_numpy()
    c_indices = candidates["index"].to_numpy(dtype=int)
    c_poss = candidates["possession"].to_numpy(dtype=int)
    c_periods = candidates["period"].to_numpy(dtype=int)
    c_minutes = candidates["minute"].to_numpy(dtype=int)
    c_seconds = candidates["second"].to_numpy(dtype=int)
    c_psec = candidates["period_sec"].to_numpy(dtype=float)
    c_types = candidates["type"].astype(str).to_numpy()
    c_teams = candidates["team"].astype(str).to_numpy()
    c_carrier_keys = _resolve_carrier_keys(candidates)
    c_att_score = candidates["attacking_team_score"].to_numpy(dtype=int)
    c_def_score = candidates["defending_team_score"].to_numpy(dtype=int)
    c_score_diff = candidates["score_diff_defending"].to_numpy(dtype=int)
    c_poss_elapsed = candidates["possession_elapsed_s"].to_numpy(dtype=float)
    c_prev_dt = candidates["prev_event_dt_s"].to_numpy(dtype=float)
    c_prev_dx = candidates["prev_ball_dx_m"].to_numpy(dtype=float)
    c_prev_speed = candidates["prev_ball_speed_mps"].to_numpy(dtype=float)

    if "play_pattern" in candidates.columns:
        c_play_pattern = np.array([_normalize_play_pattern(v) for v in candidates["play_pattern"]])
    else:
        c_play_pattern = np.full(len(candidates), "Regular Play", dtype=object)

    # Warning-free boolean conversion (avoids pandas fillna downcasting FutureWarning)
    if "under_pressure" in candidates.columns:
        c_pressure = candidates["under_pressure"].eq(True).to_numpy(dtype=int)
    else:
        c_pressure = np.zeros(len(candidates), dtype=int)

    match_id_val = (
        int(match_meta["match_id"])
        if match_meta and "match_id" in match_meta
        else int(candidates["match_id"].iloc[0])
        if "match_id" in candidates.columns
        else -1
    )
    t_slug = match_meta.get("tournament_slug", "unknown") if match_meta else "unknown"
    t_name = match_meta.get("tournament_name", "unknown") if match_meta else "unknown"

    mid_y_m = PITCH_WIDTH_METRES / 2.0
    rows: List[Dict] = []
    last_kept_by_carrier: Dict[Tuple[int, int, str], float] = {}

    for i in range(len(candidates)):
        cx_yd = c_x_yd[i]
        cy_yd = c_y_yd[i]
        if np.isnan(cx_yd) or np.isnan(cy_yd):
            continue

        cx_m = cx_yd * YARDS_TO_METRES
        cy_m = cy_yd * YARDS_TO_METRES
        event_id = c_ids[i]

        fx_m, fy_m, is_tm, is_actor, is_keeper = frame_map[event_id]

        # Detect corrupted/inverted 360 freeze frames where actor is at the mirrored pitch end.
        # In StatsBomb 360, these frames also invert `teammate` polarity (belonging to a simultaneous
        # opposing Duel), so dropping them prevents misidentifying the ball carrier as a defender at ~0.15 m.
        frame_is_flipped = False
        has_actor = bool(np.any(is_actor))
        if has_actor:
            act_pos = int(np.argmax(is_actor))
            ax_m = float(fx_m[act_pos])
            ay_m = float(fy_m[act_pos])
            d_direct = float(np.hypot(ax_m - cx_m, ay_m - cy_m))
            d_flipped = float(
                np.hypot((PITCH_LENGTH_METRES - ax_m) - cx_m, (PITCH_WIDTH_METRES - ay_m) - cy_m)
            )
            if d_flipped + 5.0 < d_direct:
                frame_is_flipped = True

        if frame_is_flipped:
            if config.drop_flipped_frames:
                if diagnostics is not None:
                    diagnostics["n_dropped_flipped_frames"] = (
                        diagnostics.get("n_dropped_flipped_frames", 0) + 1
                    )
                continue
            else:
                # Legacy fallback if explicitly requested: flip BOTH coordinates and teammate flags
                fx_m = PITCH_LENGTH_METRES - fx_m
                fy_m = PITCH_WIDTH_METRES - fy_m
                is_tm = ~is_tm

        def_mask = ~is_tm
        if config.exclude_keepers:
            def_mask = def_mask & (~is_keeper)

        if not np.any(def_mask):
            continue

        def_fx = fx_m[def_mask]
        def_fy = fy_m[def_mask]
        def_dists = np.hypot(def_fx - cx_m, def_fy - cy_m)

        # Sort defenders by distance to carrier for 1st- and 2nd-nearest defender geometry
        order_def = np.argsort(def_dists)
        nearest_pos = int(order_def[0])
        nearest_dist_m = float(def_dists[nearest_pos])
        if nearest_dist_m > config.defender_radius_m:
            continue

        per_i = int(c_periods[i])
        poss_i = int(c_poss[i])
        psec_i = float(c_psec[i])
        ev_idx_i = int(c_indices[i])
        att_team = c_teams[i]
        def_team = opp_team_map.get(att_team)

        # Check tackle matching BEFORE committing the cooldown slot so excluded simultaneous
        # contact events don't consume cooldown for a genuine subsequent event.
        label = 0
        time_to_tackle_s = np.nan
        tackle_spatial_dist_m = np.nan
        matched_tackle_index = -1
        has_simultaneous_tackle = False

        if def_team is not None:
            t_pack = tackle_groups.get((per_i, def_team))
            if t_pack is not None:
                t_sec, t_idx, tx_m, ty_m = t_pack
                dt = t_sec - psec_i

                # Detect simultaneous tackle contact at dt == 0.0 (symmetric index window <= 3)
                sim_mask = (dt == 0.0) & (np.abs(t_idx - ev_idx_i) <= 3)
                if np.any(sim_mask):
                    sim_dist = np.hypot(tx_m[sim_mask] - cx_m, ty_m[sim_mask] - cy_m)
                    if np.any(sim_dist <= config.tackle_match_radius_m):
                        has_simultaneous_tackle = True

                if has_simultaneous_tackle and config.exclude_simultaneous_tackles:
                    if diagnostics is not None:
                        diagnostics["n_excluded_simultaneous_tackles"] = (
                            diagnostics.get("n_excluded_simultaneous_tackles", 0) + 1
                        )
                    continue

                if config.exclude_simultaneous_tackles:
                    time_mask = (dt > 0.0) & (dt <= config.tackle_window_s)
                else:
                    time_mask = sim_mask | ((dt > 0.0) & (dt <= config.tackle_window_s))

                if np.any(time_mask):
                    cand_tx = tx_m[time_mask]
                    cand_ty = ty_m[time_mask]
                    cand_tidx = t_idx[time_mask]
                    tdist = np.hypot(cand_tx - cx_m, cand_ty - cy_m)

                    if c_types[i] == "Carry" and not np.isnan(ce_x_yd[i]):
                        tdist_end = np.hypot(
                            cand_tx - ce_x_yd[i] * YARDS_TO_METRES,
                            cand_ty - ce_y_yd[i] * YARDS_TO_METRES,
                        )
                        tdist = np.minimum(tdist, tdist_end)

                    spatial_mask = tdist <= config.tackle_match_radius_m
                    if np.any(spatial_mask):
                        matched_dts = dt[time_mask][spatial_mask]
                        matched_dists = tdist[spatial_mask]
                        matched_idxs = cand_tidx[spatial_mask]
                        best_k = int(np.argmin(matched_dts))
                        label = 1
                        time_to_tackle_s = float(matched_dts[best_k])
                        tackle_spatial_dist_m = float(matched_dists[best_k])
                        matched_tackle_index = int(matched_idxs[best_k])

        carrier_key = str(c_carrier_keys[i])
        if config.cooldown_s > 0.0:
            cd_key = (per_i, poss_i, carrier_key)
            prev_t = last_kept_by_carrier.get(cd_key)
            if prev_t is not None and (psec_i - prev_t) < config.cooldown_s:
                continue
            last_kept_by_carrier[cd_key] = psec_i

        def_x_m = float(def_fx[nearest_pos])
        def_y_m = float(def_fy[nearest_pos])

        # Core goal-distance & goal-side geometry
        def_dist_to_goal_m = float(
            np.hypot(DEFENDER_GOAL_X_METRES - def_x_m, DEFENDER_GOAL_Y_METRES - def_y_m)
        )
        carrier_dist_to_goal_m = float(
            np.hypot(DEFENDER_GOAL_X_METRES - cx_m, DEFENDER_GOAL_Y_METRES - cy_m)
        )
        is_goal_side = int(def_dist_to_goal_m < carrier_dist_to_goal_m)
        is_goal_side_x = int(def_x_m > cx_m)

        # Enriched 360 spatial geometry (strictly at instant t)
        dist_to_touchline_m = float(min(cy_m, PITCH_WIDTH_METRES - cy_m))
        dist_to_byline_m = float(max(0.0, PITCH_LENGTH_METRES - cx_m))
        dist_from_center_y_m = float(abs(cy_m - mid_y_m))

        # Cosine of angle between (carrier -> defender's goal) and (carrier -> nearest defender):
        # +1 = directly goal-side blocking goal, 0 = side-by-side, -1 = chasing from directly behind
        vg_x = DEFENDER_GOAL_X_METRES - cx_m
        vg_y = DEFENDER_GOAL_Y_METRES - cy_m
        vd_x = def_x_m - cx_m
        vd_y = def_y_m - cy_m
        denom = max(carrier_dist_to_goal_m * nearest_dist_m, 1e-6)
        defender_goal_angle_cos = float(np.clip((vg_x * vd_x + vg_y * vd_y) / denom, -1.0, 1.0))

        # Defender positioned inside carrier relative to pitch center (trapping carrier toward touchline)
        defender_touchline_trap = int(abs(def_y_m - mid_y_m) < dist_from_center_y_m)

        # 2nd-nearest defender & immediate defensive cover
        if len(order_def) >= 2:
            second_def_dist_m = float(min(def_dists[int(order_def[1])], _MISSING_PLAYER_DIST_CAP_M))
        else:
            second_def_dist_m = _MISSING_PLAYER_DIST_CAP_M
        defender_cover_gap_m = float(max(0.0, second_def_dist_m - nearest_dist_m))

        n_defenders_5m = int(np.sum(def_dists <= 5.0))
        n_def_teammates_10m = max(0, int(np.sum(def_dists <= config.context_radius_m)) - 1)

        # Count defending players within 10 m who are goal-side of the ball carrier
        def_goal_dists = np.hypot(DEFENDER_GOAL_X_METRES - def_fx, DEFENDER_GOAL_Y_METRES - def_fy)
        n_defenders_10m_goal_side = int(
            np.sum((def_dists <= config.context_radius_m) & (def_goal_dists < carrier_dist_to_goal_m))
        )

        # Attacking teammates (opponents of the defender, excluding the ball carrier)
        if has_actor:
            other_att_mask = is_tm & (~is_actor)
            if np.any(other_att_mask):
                att_dists = np.hypot(fx_m[other_att_mask] - cx_m, fy_m[other_att_mask] - cy_m)
                n_att_opponents_10m = int(np.sum(att_dists <= config.context_radius_m))
                nearest_att_option_dist_m = float(min(float(np.min(att_dists)), _MISSING_PLAYER_DIST_CAP_M))
            else:
                n_att_opponents_10m = 0
                nearest_att_option_dist_m = _MISSING_PLAYER_DIST_CAP_M
        else:
            if np.any(is_tm):
                att_dists_all = np.hypot(fx_m[is_tm] - cx_m, fy_m[is_tm] - cy_m)
                other_dists = att_dists_all[att_dists_all > 1.0]
                if len(other_dists) > 0:
                    n_att_opponents_10m = int(np.sum(other_dists <= config.context_radius_m))
                    nearest_att_option_dist_m = float(min(float(np.min(other_dists)), _MISSING_PLAYER_DIST_CAP_M))
                else:
                    n_att_opponents_10m = 0
                    nearest_att_option_dist_m = _MISSING_PLAYER_DIST_CAP_M
            else:
                n_att_opponents_10m = 0
                nearest_att_option_dist_m = _MISSING_PLAYER_DIST_CAP_M

        local_density_ratio_10m = float((n_def_teammates_10m + 1.0) / (n_att_opponents_10m + 1.0))
        n_visible_defenders = int(np.sum(~is_tm))
        n_visible_attackers = int(np.sum(is_tm))
        in_def_box = int(cx_yd >= 102.0 and 18.0 <= cy_yd <= 62.0)

        rows.append(
            {
                "event_id": event_id,
                "match_id": match_id_val,
                "tournament_slug": t_slug,
                "tournament_name": t_name,
                "event_index": ev_idx_i,
                "possession": poss_i,
                "period": per_i,
                "is_second_half_or_et": int(per_i >= 2),
                "minute": int(c_minutes[i]),
                "second": int(c_seconds[i]),
                "minute_exact": float(c_minutes[i]) + float(c_seconds[i]) / 60.0,
                "period_sec": psec_i,
                "event_type": c_types[i],
                "play_pattern": str(c_play_pattern[i]),
                "attacking_team": att_team,
                "defending_team": def_team,
                "under_pressure": int(c_pressure[i]),
                "carrier_x_yd": float(cx_yd),
                "carrier_y_yd": float(cy_yd),
                "carrier_x_m": float(cx_m),
                "carrier_y_m": float(cy_m),
                "defender_x_m": def_x_m,
                "defender_y_m": def_y_m,
                # --- Proposal Section 4.3 Baseline Spatial Features ---
                "defender_dist_m": nearest_dist_m,
                "defender_dist_to_goal_m": def_dist_to_goal_m,
                "carrier_dist_to_goal_m": carrier_dist_to_goal_m,
                "goal_dist_diff_m": def_dist_to_goal_m - carrier_dist_to_goal_m,
                "is_goal_side": is_goal_side,
                "is_goal_side_x": is_goal_side_x,
                "pitch_zone": assign_pitch_zone(cx_yd, cy_yd),
                "in_defending_box": in_def_box,
                "n_def_teammates_10m": n_def_teammates_10m,
                "n_att_opponents_10m": n_att_opponents_10m,
                "local_num_advantage_10m": (n_def_teammates_10m + 1) - (n_att_opponents_10m + 1),
                # --- Enriched Leak-Free 360 Spatial Geometry ---
                "dist_to_touchline_m": dist_to_touchline_m,
                "dist_to_byline_m": dist_to_byline_m,
                "dist_from_center_y_m": dist_from_center_y_m,
                "defender_goal_angle_cos": defender_goal_angle_cos,
                "defender_touchline_trap": defender_touchline_trap,
                "second_defender_dist_m": second_def_dist_m,
                "defender_cover_gap_m": defender_cover_gap_m,
                "n_defenders_5m": n_defenders_5m,
                "n_defenders_10m_goal_side": n_defenders_10m_goal_side,
                "nearest_att_option_dist_m": nearest_att_option_dist_m,
                "local_density_ratio_10m": local_density_ratio_10m,
                "n_visible_players": int(len(fx_m)),
                "n_visible_defenders": n_visible_defenders,
                "n_visible_attackers": n_visible_attackers,
                # --- Enriched Strictly Pre-Event Possession Kinematics ---
                "possession_elapsed_s": float(c_poss_elapsed[i]),
                "prev_event_dt_s": float(c_prev_dt[i]),
                "prev_ball_dx_m": float(c_prev_dx[i]),
                "prev_ball_speed_mps": float(c_prev_speed[i]),
                # --- Match State & Labels/Diagnostics ---
                "frame_was_flipped": int(frame_is_flipped),
                "attacking_team_score": int(c_att_score[i]),
                "defending_team_score": int(c_def_score[i]),
                "score_diff_defending": int(c_score_diff[i]),
                "label": label,
                "time_to_tackle_s": time_to_tackle_s,
                "tackle_spatial_dist_m": tackle_spatial_dist_m,
                "matched_tackle_index": matched_tackle_index,
            }
        )

    return pd.DataFrame(rows)
