"""Project configuration, competition metadata, and domain constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple


@dataclass(frozen=True)
class CompetitionSpec:
    name: str
    slug: str
    competition_id: int
    season_id: int
    expected_matches: int


COMPETITIONS: Tuple[CompetitionSpec, ...] = (
    CompetitionSpec(
        name="UEFA Euro 2020",
        slug="euro_2020",
        competition_id=55,
        season_id=43,
        expected_matches=51,
    ),
    CompetitionSpec(
        name="FIFA World Cup 2022",
        slug="wc_2022",
        competition_id=43,
        season_id=106,
        expected_matches=64,
    ),
    CompetitionSpec(
        name="UEFA Euro 2024",
        slug="euro_2024",
        competition_id=55,
        season_id=282,
        expected_matches=51,
    ),
)

COMPETITION_BY_SLUG: Dict[str, CompetitionSpec] = {c.slug: c for c in COMPETITIONS}

# StatsBomb coordinate system: 120 x 80 yards (acting team attacks left -> right toward (120, 40))
PITCH_LENGTH_YARDS: float = 120.0
PITCH_WIDTH_YARDS: float = 80.0
YARDS_TO_METRES: float = 0.9144
PITCH_LENGTH_METRES: float = PITCH_LENGTH_YARDS * YARDS_TO_METRES  # 109.728 m
PITCH_WIDTH_METRES: float = PITCH_WIDTH_YARDS * YARDS_TO_METRES    # 73.152 m

# Defender's own goal in the ball carrier's (acting team's) frame of reference
DEFENDER_GOAL_X_YARDS: float = 120.0
DEFENDER_GOAL_Y_YARDS: float = 40.0
DEFENDER_GOAL_X_METRES: float = DEFENDER_GOAL_X_YARDS * YARDS_TO_METRES
DEFENDER_GOAL_Y_METRES: float = DEFENDER_GOAL_Y_YARDS * YARDS_TO_METRES

# Ball-carrier event types defined in the project proposal
# Note: StatsBomb names Ball Receipt with a trailing asterisk ("Ball Receipt*").
BALL_CARRIER_EVENTS: Tuple[str, ...] = ("Carry", "Dribble", "Ball Receipt*")

# Default decision-point & label parameters (all distances in metres)
DEFAULT_DEFENDER_RADIUS_M: float = 5.0          # Max distance for nearest defender to qualify
DEFAULT_CONTEXT_RADIUS_M: float = 10.0          # Radius for counting nearby teammates/opponents
DEFAULT_TACKLE_WINDOW_S: float = 3.0            # Future time window for a tackle duel
DEFAULT_TACKLE_MATCH_RADIUS_M: float = 8.0      # Max spatial distance between carrier & tackle duel
DEFAULT_EXCLUDE_KEEPERS: bool = True            # Exclude GK when selecting nearest defender
DEFAULT_COOLDOWN_S: float = 2.0                 # Per-(period, possession, carrier) cooldown
DEFAULT_DEDUP_SAME_TIMESTAMP: bool = True       # Collapse simultaneous Ball Receipt* + Carry pairs
DEFAULT_DROP_FLIPPED_FRAMES: bool = True        # Drop inverted 360 frames where teammate polarity is corrupted
DEFAULT_EXCLUDE_SIMULTANEOUS_TACKLES: bool = True  # Exclude dt == 0.0 contact frames (not pre-decision)

# Sensitivity analysis grid
SENSITIVITY_DEFENDER_RADII_M: Tuple[float, ...] = (3.0, 5.0, 7.0)
SENSITIVITY_TACKLE_WINDOWS_S: Tuple[float, ...] = (2.0, 3.0, 5.0)

# Exclude penalty shootouts (period == 5); keep regular time (1, 2) and extra time (3, 4)
VALID_PERIODS: Tuple[int, ...] = (1, 2, 3, 4)


def default_data_dir() -> Path:
    """Return a sensible cache directory for both Kaggle and local runs."""
    kaggle_working = Path("/kaggle/working")
    if kaggle_working.exists():
        return kaggle_working / "data_cache"
    return Path("data")
