"""StatsBomb Open Data + 360 freeze-frame loader with Parquet caching.

Works identically on Kaggle (/kaggle/working/data_cache) and locally (./data).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import pandas as pd
from statsbombpy import sb
from statsbombpy.api_client import NoAuthWarning
from tqdm.auto import tqdm

from .config import COMPETITIONS, CompetitionSpec, default_data_dir

warnings.filterwarnings("ignore", category=NoAuthWarning)


def get_match_catalog(
    competitions: Iterable[CompetitionSpec] = COMPETITIONS,
    cache_dir: Optional[Path] = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch and cache the combined match table for the target 360 competitions."""
    base_dir = Path(cache_dir) if cache_dir is not None else default_data_dir()
    base_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = base_dir / "matches_catalog.parquet"

    if catalog_path.exists() and not force_refresh:
        return pd.read_parquet(catalog_path)

    frames: List[pd.DataFrame] = []
    for comp in competitions:
        df = sb.matches(competition_id=comp.competition_id, season_id=comp.season_id)
        df = df.copy()
        df["tournament_name"] = comp.name
        df["tournament_slug"] = comp.slug
        df["competition_id"] = comp.competition_id
        df["season_id"] = comp.season_id
        frames.append(df)

    catalog = pd.concat(frames, ignore_index=True)
    catalog = catalog.sort_values(["tournament_slug", "match_date", "match_id"]).reset_index(
        drop=True
    )
    catalog.to_parquet(catalog_path, index=False)
    return catalog


def load_match_events_and_frames(
    match_id: int,
    cache_dir: Optional[Path] = None,
    force_refresh: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load events and 360 freeze frames for a single match, caching to Parquet."""
    base_dir = Path(cache_dir) if cache_dir is not None else default_data_dir()
    events_dir = base_dir / "events"
    frames_dir = base_dir / "frames"
    events_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    events_path = events_dir / f"{match_id}.parquet"
    frames_path = frames_dir / f"{match_id}.parquet"

    if events_path.exists() and not force_refresh:
        events = pd.read_parquet(events_path)
    else:
        events = sb.events(match_id=match_id)
        # Convert nested/mixed object columns cleanly for Parquet serialization
        events = _sanitize_for_parquet(events)
        events.to_parquet(events_path, index=False)

    if frames_path.exists() and not force_refresh:
        frames = pd.read_parquet(frames_path)
    else:
        try:
            frames = sb.frames(match_id=match_id, fmt="dataframe")
        except Exception as exc:
            # Record empty DataFrame if 360 data is missing for a match
            warnings.warn(f"No 360 frames returned for match_id={match_id}: {exc}")
            frames = pd.DataFrame(
                columns=["id", "visible_area", "teammate", "actor", "keeper", "location", "match_id"]
            )
        frames = _sanitize_for_parquet(frames)
        frames.to_parquet(frames_path, index=False)

    return events, frames


def download_all_matches(
    match_ids: Iterable[int],
    cache_dir: Optional[Path] = None,
    force_refresh: bool = False,
    show_progress: bool = True,
) -> Tuple[int, List[int]]:
    """Pre-download and cache events + 360 frames for a list of match IDs.

    Returns (num_loaded, failed_match_ids).
    """
    match_id_list = list(match_ids)
    iterator = tqdm(match_id_list, desc="Caching StatsBomb 360 matches") if show_progress else match_id_list
    loaded = 0
    failed: List[int] = []

    for mid in iterator:
        try:
            load_match_events_and_frames(
                match_id=int(mid),
                cache_dir=cache_dir,
                force_refresh=force_refresh,
            )
            loaded += 1
        except Exception as exc:
            warnings.warn(f"Failed to load match_id={mid}: {exc}")
            failed.append(int(mid))

    return loaded, failed


def _sanitize_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """Keep list-of-float coordinate columns intact while stringifying heterogeneous object columns."""
    out = df.copy()
    keep_list_cols = {
        "location",
        "pass_end_location",
        "carry_end_location",
        "shot_end_location",
        "goalkeeper_end_location",
        "visible_area",
    }
    for col in out.columns:
        if col in keep_list_cols:
            continue
        if out[col].dtype == object or str(out[col].dtype) == "string":
            # Check if column contains dicts/lists (e.g., tactics, related_events, shot_freeze_frame)
            non_null = out[col].dropna()
            if not non_null.empty and non_null.map(lambda v: isinstance(v, (dict, list))).any():
                out[col] = out[col].map(lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))
    return out
