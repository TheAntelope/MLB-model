"""Unit tests for the score predictor.

These tests focus on the math, not the network. They confirm the
predictor:
  - Defaults to league-average totals when inputs are missing.
  - Pushes the total up against weak pitching.
  - Pushes the total down against an ace + lockdown bullpen.
  - Gives the home team a small edge.
"""

from __future__ import annotations

from mlb_model.mlb_api import (
    GameMatchup,
    PitcherStats,
    TeamBattingStats,
    TeamPitchingStats,
)
from mlb_model.predictor import (
    LEAGUE_AVG_RUNS_PER_GAME,
    expected_runs_allowed,
    predict_game,
    predict_team_runs,
)


def _matchup() -> GameMatchup:
    return GameMatchup(
        game_pk=1,
        game_date="2026-05-03T17:05:00Z",
        status="Preview",
        home_team_id=147,
        home_team_name="New York Yankees",
        away_team_id=111,
        away_team_name="Boston Red Sox",
        home_probable_pitcher=PitcherStats(person_id=1, full_name="A", era=4.20),
        away_probable_pitcher=PitcherStats(person_id=2, full_name="B", era=4.20),
        venue="Yankee Stadium",
    )


def test_missing_inputs_default_to_league_average():
    runs = predict_team_runs(
        own_offense=None, opp_starter=None, opp_bullpen_era=None, is_home=False
    )
    assert abs(runs - LEAGUE_AVG_RUNS_PER_GAME) < 0.01


def test_home_team_gets_small_bonus():
    home = predict_team_runs(None, None, None, is_home=True)
    away = predict_team_runs(None, None, None, is_home=False)
    assert home > away
    assert (home - away) < 0.5  # bonus is small, not huge


def test_strong_offense_against_bad_pitching_predicts_more_runs():
    weak_pitcher = PitcherStats(person_id=99, full_name="Bad", era=6.00)
    strong_offense = TeamBattingStats(team_id=1, ops=0.820)
    runs = predict_team_runs(
        own_offense=strong_offense,
        opp_starter=weak_pitcher,
        opp_bullpen_era=5.50,
        is_home=False,
    )
    assert runs > LEAGUE_AVG_RUNS_PER_GAME + 1.0


def test_ace_pitcher_suppresses_runs():
    ace = PitcherStats(person_id=99, full_name="Ace", era=2.20)
    runs = predict_team_runs(
        own_offense=TeamBattingStats(team_id=1, ops=0.720),
        opp_starter=ace,
        opp_bullpen_era=2.80,
        is_home=False,
    )
    assert runs < LEAGUE_AVG_RUNS_PER_GAME - 1.0


def test_expected_runs_allowed_blends_starter_and_bullpen():
    starter = PitcherStats(person_id=1, full_name="X", era=3.00)
    blended = expected_runs_allowed(starter, bullpen_era=5.00)
    # Starter ~5.2 of 9 IP, so blended sits between starter and bullpen.
    assert 3.00 < blended < 5.00


def test_predict_game_returns_winner_and_total():
    m = _matchup()
    home_bat = TeamBattingStats(team_id=147, ops=0.760)
    away_bat = TeamBattingStats(team_id=111, ops=0.700)
    home_pit = TeamPitchingStats(team_id=147, team_era=3.50, bullpen_era=3.20)
    away_pit = TeamPitchingStats(team_id=111, team_era=4.80, bullpen_era=4.90)
    pred = predict_game(m, home_bat, away_bat, home_pit, away_pit)
    assert pred.predicted_winner == "New York Yankees"
    assert pred.predicted_total == round(pred.home.expected_runs + pred.away.expected_runs, 1)
    assert pred.home.predicted_runs == pred.home.expected_runs
    assert pred.away.predicted_runs == pred.away.expected_runs
    assert 4.0 < pred.predicted_total < 16.0


def test_predict_game_attaches_odds():
    m = _matchup()
    home_bat = TeamBattingStats(team_id=147, ops=0.760)
    away_bat = TeamBattingStats(team_id=111, ops=0.700)
    home_pit = TeamPitchingStats(team_id=147, team_era=3.50, bullpen_era=3.20)
    away_pit = TeamPitchingStats(team_id=111, team_era=4.80, bullpen_era=4.90)
    pred = predict_game(m, home_bat, away_bat, home_pit, away_pit)
    payload = pred.to_dict()
    assert "odds" in payload
    assert {"moneyline", "run_line", "total"} <= set(payload["odds"].keys())
    # Favorite (Yankees, home) should have a more negative ML price.
    ml = payload["odds"]["moneyline"]
    assert ml["home"]["american"] < ml["away"]["american"]
