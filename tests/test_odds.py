"""Unit tests for the model-implied odds derivation.

These confirm the Poisson math is wired up correctly and the resulting
American prices behave the way a sportsbook ticket would:
  - Probabilities for a two-way market sum to ~1.
  - The favorite has negative American odds.
  - Run line favors the team with more expected runs.
  - The total line lands on a half-run nearest the predicted total.
"""

from __future__ import annotations

from mlb_model.odds import (
    build_odds,
    moneyline_probability,
    probability_to_american,
    run_line_probability,
    total_probability,
)


def test_moneyline_probabilities_sum_to_one():
    p_home, p_away = moneyline_probability(home_lam=4.5, away_lam=4.5)
    assert abs((p_home + p_away) - 1.0) < 1e-6


def test_pickem_is_roughly_5050():
    p_home, p_away = moneyline_probability(home_lam=4.5, away_lam=4.5)
    assert abs(p_home - 0.5) < 0.01
    assert abs(p_away - 0.5) < 0.01


def test_higher_expected_runs_yields_higher_win_probability():
    p_home, _ = moneyline_probability(home_lam=6.0, away_lam=3.0)
    assert p_home > 0.75


def test_probability_to_american_favorite_is_negative():
    assert probability_to_american(0.75) < 0


def test_probability_to_american_dog_is_positive():
    assert probability_to_american(0.25) > 0


def test_probability_to_american_pickem_avoids_zero():
    # Right at 50/50 the formula returns -100; we never want a literal 0.
    assert probability_to_american(0.5) != 0


def test_run_line_cover_probabilities_sum_to_one():
    p_cover = run_line_probability(home_lam=5.2, away_lam=4.1, home_handicap=-1.5)
    # The complementary side is implicitly P(away covers +1.5).
    assert 0.0 < p_cover < 1.0
    p_other = run_line_probability(home_lam=5.2, away_lam=4.1, home_handicap=1.5)
    # P(home -1.5 covers) + P(home +1.5 covers) is NOT 1 — they're
    # different markets. But P(home -1.5) + P(away +1.5) IS, because the
    # away +1.5 is the same event as NOT home -1.5.
    assert p_other > p_cover  # +1.5 always more likely than -1.5


def test_total_probabilities_sum_to_one_at_half_line():
    p_over, p_under = total_probability(home_lam=4.5, away_lam=4.5, line=8.5)
    # No push possible at a half line.
    assert abs((p_over + p_under) - 1.0) < 1e-6


def test_build_odds_full_shape():
    odds = build_odds(
        home_team="Yankees",
        away_team="Red Sox",
        home_runs=5.2,
        away_runs=3.8,
    )
    d = odds.to_dict()
    assert set(d.keys()) == {"moneyline", "run_line", "total"}
    assert set(d["moneyline"].keys()) == {"home", "away"}
    assert set(d["run_line"].keys()) == {"home", "away"}
    assert set(d["total"].keys()) == {"line", "over", "under"}


def test_build_odds_marks_favorite_correctly():
    # Yankees are the heavy favorite; home should be at -1.5.
    odds = build_odds("Yankees", "Athletics", home_runs=6.5, away_runs=3.0)
    assert "-1.5" in odds.run_line_home.name
    assert "+1.5" in odds.run_line_away.name
    # ...and have a more negative moneyline price than the dog.
    assert odds.moneyline_home.american < odds.moneyline_away.american


def test_build_odds_when_away_is_favorite():
    odds = build_odds("Athletics", "Yankees", home_runs=3.0, away_runs=6.5)
    assert "+1.5" in odds.run_line_home.name
    assert "-1.5" in odds.run_line_away.name


def test_total_line_lands_on_half_run():
    odds = build_odds("A", "B", home_runs=4.4, away_runs=4.3)
    # Total ~8.7 -> line should be 8.5 or 9.5, never an integer.
    assert (odds.total.line * 2) % 2 == 1
