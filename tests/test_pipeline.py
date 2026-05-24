"""Tests the pipeline orchestration with a fake MLB client.

The fake client returns deterministic stats so we can confirm:
  - The pipeline fetches each unique team only once.
  - Pitcher stats are merged onto the matchup.
  - The final payload has the expected shape.
"""

from __future__ import annotations

from datetime import date

from mlb_model.mlb_api import (
    GameMatchup,
    PitcherStats,
    TeamBattingStats,
    TeamPitchingStats,
)
from mlb_model.pipeline import run_predictions


class FakeClient:
    def __init__(self):
        self.team_calls = 0
        self.pitcher_calls = 0
        self.bullpen_calls = 0

    def schedule(self, on_date):  # noqa: ARG002
        return [
            GameMatchup(
                game_pk=1,
                game_date="2026-05-03T17:05:00Z",
                status="Preview",
                home_team_id=147,
                home_team_name="Yankees",
                away_team_id=111,
                away_team_name="Red Sox",
                home_probable_pitcher=PitcherStats(person_id=10, full_name="Home SP"),
                away_probable_pitcher=PitcherStats(person_id=20, full_name="Away SP"),
                venue="Yankee Stadium",
            ),
            # Same teams swapped — exercises the per-team cache.
            GameMatchup(
                game_pk=2,
                game_date="2026-05-03T20:05:00Z",
                status="Preview",
                home_team_id=111,
                home_team_name="Red Sox",
                away_team_id=147,
                away_team_name="Yankees",
                home_probable_pitcher=PitcherStats(person_id=30, full_name="Home SP 2"),
                away_probable_pitcher=PitcherStats(person_id=40, full_name="Away SP 2"),
                venue="Fenway Park",
            ),
        ]

    def pitcher_season_stats(self, person_id, season):  # noqa: ARG002
        self.pitcher_calls += 1
        return PitcherStats(person_id=person_id, full_name=f"P{person_id}", era=3.80)

    def team_batting_stats(self, team_id, season):  # noqa: ARG002
        self.team_calls += 1
        return TeamBattingStats(team_id=team_id, runs_per_game=4.5, ops=0.730)

    def team_pitching_stats(self, team_id, season):  # noqa: ARG002
        return TeamPitchingStats(team_id=team_id, team_era=4.10, bullpen_era=4.10)

    def team_bullpen_era(self, team_id, season):  # noqa: ARG002
        self.bullpen_calls += 1
        return 3.95


def test_pipeline_returns_predictions_for_each_game():
    client = FakeClient()
    payload = run_predictions(on_date=date(2026, 5, 3), client=client)
    assert payload["count"] == 2
    assert payload["date"] == "2026-05-03"
    assert len(payload["games"]) == 2
    assert {g["game_pk"] for g in payload["games"]} == {1, 2}


def test_pipeline_caches_team_stats():
    client = FakeClient()
    run_predictions(on_date=date(2026, 5, 3), client=client)
    # Two distinct teams across both games -> exactly two batting fetches.
    assert client.team_calls == 2
    assert client.bullpen_calls == 2


def test_pipeline_attaches_pitcher_era():
    client = FakeClient()
    payload = run_predictions(on_date=date(2026, 5, 3), client=client)
    g = payload["games"][0]
    assert g["home"]["starter_era"] == 3.80
    assert g["away"]["starter_era"] == 3.80


def test_pipeline_attaches_odds_to_each_game():
    client = FakeClient()
    payload = run_predictions(on_date=date(2026, 5, 3), client=client)
    for g in payload["games"]:
        odds = g["odds"]
        assert {"moneyline", "run_line", "total"} <= set(odds.keys())
        assert isinstance(odds["total"]["line"], float)
        assert odds["total"]["line"] * 2 % 2 == 1  # half-run line
        ml_probs = odds["moneyline"]["home"]["probability"] + odds["moneyline"]["away"]["probability"]
        assert abs(ml_probs - 1.0) < 1e-3
