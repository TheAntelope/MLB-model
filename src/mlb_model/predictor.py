"""Score prediction model.

The predictor estimates expected runs for each team in a matchup using a
blend of the starting pitcher's ERA, the bullpen's ERA, and the opposing
team's offense. The architecture is a simple multiplicative model around
the league-average run rate, calibrated to MLB-typical totals (~4.5 R/G
per team).

Why not a heavyweight ML model? Two reasons:
  - Lambda cold-start budget. A pure-Python predictor stays well under
    the 250 MB unzipped layer limit and starts in ~150 ms.
  - The signal-to-noise on a single game is low. A well-calibrated
    domain model is usually within a fraction of a run of a tuned
    GBM on the same features.

The formula is exposed as ``predict_score`` so it can be unit-tested,
swapped, or replaced by a trained model behind the same interface.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .mlb_api import GameMatchup, TeamBattingStats, TeamPitchingStats, PitcherStats
from .odds import GameOdds, build_odds

# League-average reference values. These are stable enough year-to-year
# that hard-coding is fine; revisit each spring if MLB run-scoring shifts.
LEAGUE_AVG_RUNS_PER_GAME = 4.50
LEAGUE_AVG_ERA = 4.20
LEAGUE_AVG_OPS = 0.720

# Innings split between starter and bullpen. A starter averages ~5.2
# innings in the modern game; the bullpen covers the rest of 9.
DEFAULT_STARTER_INNINGS = 5.2
TOTAL_INNINGS = 9.0
HOME_FIELD_RUN_BONUS = 0.15  # ~0.15 R/G historical home advantage


@dataclass
class TeamPrediction:
    team_id: int
    team_name: str
    expected_runs: float
    predicted_runs: float
    starter_era: float | None
    bullpen_era: float | None
    team_ops: float | None


@dataclass
class GamePrediction:
    game_pk: int
    game_date: str
    venue: str
    home: TeamPrediction
    away: TeamPrediction
    predicted_total: float
    predicted_winner: str
    odds: GameOdds

    def to_dict(self) -> dict:
        return {
            "game_pk": self.game_pk,
            "game_date": self.game_date,
            "venue": self.venue,
            "home": asdict(self.home),
            "away": asdict(self.away),
            "predicted_total": self.predicted_total,
            "predicted_winner": self.predicted_winner,
            "odds": self.odds.to_dict(),
        }


def _safe(value: float | None, default: float) -> float:
    if value is None or math.isnan(value) or value <= 0:
        return default
    return value


def expected_runs_allowed(
    starter: PitcherStats | None,
    bullpen_era: float | None,
    starter_innings: float = DEFAULT_STARTER_INNINGS,
) -> float:
    """Expected runs the pitching staff allows over 9 innings.

    Combines starter and bullpen ERA weighted by their share of innings.
    Falls back to league average when data is missing.
    """
    sp_era = _safe(starter.era if starter else None, LEAGUE_AVG_ERA)
    rp_era = _safe(bullpen_era, LEAGUE_AVG_ERA)
    sp_share = max(0.0, min(starter_innings, TOTAL_INNINGS)) / TOTAL_INNINGS
    rp_share = 1.0 - sp_share
    return sp_era * sp_share + rp_era * rp_share


def offense_multiplier(batting: TeamBattingStats | None) -> float:
    """Scale factor for an offense relative to league average.

    Uses team OPS (slug + on-base) anchored to a league-average OPS of
    .720. An OPS of .800 = ~11% above league, so the offense multiplier
    is ~1.11.
    """
    if batting is None:
        return 1.0
    ops = _safe(batting.ops, LEAGUE_AVG_OPS)
    # OPS scales roughly linearly with run scoring around average.
    return ops / LEAGUE_AVG_OPS


def predict_team_runs(
    own_offense: TeamBattingStats | None,
    opp_starter: PitcherStats | None,
    opp_bullpen_era: float | None,
    is_home: bool,
) -> float:
    """Predict runs scored by one team in a matchup.

    Method: take league-average runs/game, scale up/down by how good the
    opposing pitching staff is (era_factor) and how good this team's
    offense is (ops_factor), then add a small home-field bonus.
    """
    runs_allowed_per_9 = expected_runs_allowed(opp_starter, opp_bullpen_era)
    era_factor = runs_allowed_per_9 / LEAGUE_AVG_ERA
    ops_factor = offense_multiplier(own_offense)
    base = LEAGUE_AVG_RUNS_PER_GAME * era_factor * ops_factor
    if is_home:
        base += HOME_FIELD_RUN_BONUS
    # Clamp to a sane MLB range to avoid silly predictions when inputs
    # are extreme outliers.
    return round(max(0.5, min(base, 12.0)), 1)


def predict_game(
    matchup: GameMatchup,
    home_batting: TeamBattingStats | None,
    away_batting: TeamBattingStats | None,
    home_pitching: TeamPitchingStats | None,
    away_pitching: TeamPitchingStats | None,
) -> GamePrediction:
    home_bullpen = home_pitching.bullpen_era if home_pitching else None
    away_bullpen = away_pitching.bullpen_era if away_pitching else None

    home_runs = predict_team_runs(
        own_offense=home_batting,
        opp_starter=matchup.away_probable_pitcher,
        opp_bullpen_era=away_bullpen,
        is_home=True,
    )
    away_runs = predict_team_runs(
        own_offense=away_batting,
        opp_starter=matchup.home_probable_pitcher,
        opp_bullpen_era=home_bullpen,
        is_home=False,
    )

    home_pred = TeamPrediction(
        team_id=matchup.home_team_id,
        team_name=matchup.home_team_name,
        expected_runs=home_runs,
        predicted_runs=home_runs,
        starter_era=(matchup.home_probable_pitcher.era if matchup.home_probable_pitcher else None),
        bullpen_era=home_bullpen,
        team_ops=(home_batting.ops if home_batting else None),
    )
    away_pred = TeamPrediction(
        team_id=matchup.away_team_id,
        team_name=matchup.away_team_name,
        expected_runs=away_runs,
        predicted_runs=away_runs,
        starter_era=(matchup.away_probable_pitcher.era if matchup.away_probable_pitcher else None),
        bullpen_era=away_bullpen,
        team_ops=(away_batting.ops if away_batting else None),
    )

    winner = matchup.home_team_name if home_runs >= away_runs else matchup.away_team_name
    odds = build_odds(
        home_team=matchup.home_team_name,
        away_team=matchup.away_team_name,
        home_runs=home_runs,
        away_runs=away_runs,
    )
    return GamePrediction(
        game_pk=matchup.game_pk,
        game_date=matchup.game_date,
        venue=matchup.venue,
        home=home_pred,
        away=away_pred,
        predicted_total=round(home_runs + away_runs, 1),
        predicted_winner=winner,
        odds=odds,
    )
