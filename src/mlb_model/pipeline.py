"""End-to-end prediction pipeline.

Used by both the scheduled Lambda (to generate the day's predictions)
and the test runner. Pure-Python so it runs identically locally and on
Lambda.
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from .mlb_api import (
    GameMatchup,
    MlbStatsClient,
    PitcherStats,
    TeamBattingStats,
    TeamPitchingStats,
)
from .predictor import GamePrediction, predict_game

LOG = logging.getLogger(__name__)
EASTERN = ZoneInfo("America/New_York")


def today_eastern() -> date:
    return datetime.now(EASTERN).date()


def _fetch_team_context(
    client: MlbStatsClient,
    team_id: int,
    season: int,
    cache: dict[int, tuple[TeamBattingStats, TeamPitchingStats]],
) -> tuple[TeamBattingStats, TeamPitchingStats]:
    if team_id in cache:
        return cache[team_id]
    batting = client.team_batting_stats(team_id, season)
    pitching = client.team_pitching_stats(team_id, season)
    bullpen = client.team_bullpen_era(team_id, season)
    if bullpen is not None:
        pitching.bullpen_era = bullpen
    cache[team_id] = (batting, pitching)
    return batting, pitching


def _fetch_pitcher(
    client: MlbStatsClient,
    pitcher: PitcherStats | None,
    season: int,
    cache: dict[int, PitcherStats],
) -> PitcherStats | None:
    if pitcher is None:
        return None
    if pitcher.person_id in cache:
        return cache[pitcher.person_id]
    enriched = client.pitcher_season_stats(pitcher.person_id, season)
    if enriched is None:
        # Keep the name we already have so the response is still useful.
        cache[pitcher.person_id] = pitcher
        return pitcher
    # Preserve the original name if the stats endpoint didn't include it.
    if not enriched.full_name:
        enriched.full_name = pitcher.full_name
    cache[pitcher.person_id] = enriched
    return enriched


def _attach_pitcher_stats(
    client: MlbStatsClient,
    matchups: list[GameMatchup],
    season: int,
) -> None:
    pitcher_cache: dict[int, PitcherStats] = {}
    for m in matchups:
        m.home_probable_pitcher = _fetch_pitcher(
            client, m.home_probable_pitcher, season, pitcher_cache
        )
        m.away_probable_pitcher = _fetch_pitcher(
            client, m.away_probable_pitcher, season, pitcher_cache
        )


def run_predictions(
    on_date: date | None = None,
    client: MlbStatsClient | None = None,
) -> dict[str, Any]:
    """Generate predictions for all MLB games on the given date (default: today ET).

    Returns a JSON-serializable dict containing:
      - generated_at: ISO timestamp (UTC)
      - date: target date (YYYY-MM-DD)
      - count: number of games
      - games: list of game predictions
    """
    client = client or MlbStatsClient()
    target = on_date or today_eastern()
    season = target.year

    matchups = client.schedule(target)
    LOG.info("found %d matchups for %s", len(matchups), target)

    _attach_pitcher_stats(client, matchups, season)

    team_cache: dict[int, tuple[TeamBattingStats, TeamPitchingStats]] = {}
    games: list[GamePrediction] = []
    for m in matchups:
        home_bat, home_pit = _fetch_team_context(client, m.home_team_id, season, team_cache)
        away_bat, away_pit = _fetch_team_context(client, m.away_team_id, season, team_cache)
        games.append(predict_game(m, home_bat, away_bat, home_pit, away_pit))

    salami = round(sum(g.predicted_total for g in games), 1)

    return {
        "generated_at": datetime.now(tz=ZoneInfo("UTC")).isoformat(),
        "date": target.isoformat(),
        "count": len(games),
        "games": [g.to_dict() for g in games],
        "salami": {
            "predicted_total_runs": salami,
            "label": "The Salami Prediction",
            "description": "Predicted sum of total runs across all games on the slate.",
        },
    }
