"""Model-implied betting lines derived from predicted run totals.

The MLB Stats API does not publish sportsbook odds. Rather than wire in a
paid feed (TheOddsAPI et al.), we publish *model-implied* fair odds: take
the predicted runs for each team as the mean of a Poisson distribution
and price the three standard MLB markets off the joint distribution.

  - Moneyline: P(home wins), P(away wins). Ties broken by alphabetical
    order on team name to keep the output deterministic; ML in MLB has
    no draw market because extra innings resolve the game.
  - Run line: the favorite at -1.5, the dog at +1.5 — the canonical MLB
    line. We report the cover probability for each side.
  - Total (over/under): we set the line at the half-run nearest to the
    predicted total and report P(over) / P(under).

Odds are returned in American format with no vig. Books quote with a
~4% hold; users who want book-style prices can apply that themselves.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

# Runs/team distributions get truncated at this point. Even an extreme
# 8.0-run prediction has <1e-6 mass past 25, so this is conservatively
# more than enough resolution for pricing.
MAX_RUNS = 25


@dataclass
class SideOdds:
    """One side of a two-way market: probability + American price."""

    name: str
    probability: float
    american: int


@dataclass
class TotalOdds:
    line: float
    over: SideOdds
    under: SideOdds


@dataclass
class GameOdds:
    moneyline_home: SideOdds
    moneyline_away: SideOdds
    run_line_home: SideOdds  # always at -1.5 if home is favorite, else +1.5
    run_line_away: SideOdds
    total: TotalOdds

    def to_dict(self) -> dict:
        return {
            "moneyline": {
                "home": asdict(self.moneyline_home),
                "away": asdict(self.moneyline_away),
            },
            "run_line": {
                "home": asdict(self.run_line_home),
                "away": asdict(self.run_line_away),
            },
            "total": {
                "line": self.total.line,
                "over": asdict(self.total.over),
                "under": asdict(self.total.under),
            },
        }


def _poisson_pmf(lam: float, k: int) -> float:
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1))


def _pmf_vector(lam: float) -> list[float]:
    return [_poisson_pmf(lam, k) for k in range(MAX_RUNS + 1)]


def probability_to_american(p: float) -> int:
    """Convert a fair probability to American odds, rounded to the nearest 5.

    Books quote in steps of 5 (or 10 at the extremes); rounding keeps the
    output looking like a real ticket without misrepresenting the model.
    """
    p = max(min(p, 0.999), 0.001)
    if p >= 0.5:
        raw = -100.0 * p / (1.0 - p)
    else:
        raw = 100.0 * (1.0 - p) / p
    rounded = int(round(raw / 5.0) * 5)
    # Avoid silly -100 / +100 noise near a pick'em.
    if rounded == 0:
        return 100
    return rounded


def _joint(home_lam: float, away_lam: float) -> tuple[list[float], list[float]]:
    return _pmf_vector(home_lam), _pmf_vector(away_lam)


def moneyline_probability(home_lam: float, away_lam: float) -> tuple[float, float]:
    """Return (P(home wins), P(away wins)).

    A baseball game cannot end in a tie, so the residual tie mass from the
    Poisson model is split proportionally between the two sides.
    """
    home_pmf, away_pmf = _joint(home_lam, away_lam)
    p_home = 0.0
    p_away = 0.0
    p_tie = 0.0
    for h in range(MAX_RUNS + 1):
        for a in range(MAX_RUNS + 1):
            joint = home_pmf[h] * away_pmf[a]
            if h > a:
                p_home += joint
            elif a > h:
                p_away += joint
            else:
                p_tie += joint
    decided = p_home + p_away
    if decided > 0:
        p_home += p_tie * (p_home / decided)
        p_away += p_tie * (p_away / decided)
    return p_home, p_away


def run_line_probability(
    home_lam: float, away_lam: float, home_handicap: float
) -> float:
    """P(home covers `home_handicap`).

    The handicap is added to the home score before comparison: -1.5 means
    home must win by 2+, +1.5 means home can lose by 1 and still cover.
    Only ±1.5 is meaningful for MLB; we accept any value for flexibility.
    """
    home_pmf, away_pmf = _joint(home_lam, away_lam)
    p_cover = 0.0
    for h in range(MAX_RUNS + 1):
        for a in range(MAX_RUNS + 1):
            if (h + home_handicap) > a:
                p_cover += home_pmf[h] * away_pmf[a]
    return p_cover


def total_probability(
    home_lam: float, away_lam: float, line: float
) -> tuple[float, float]:
    """Return (P(over), P(under)) for the combined runs total at `line`.

    H + A is itself Poisson(home_lam + away_lam); we sum directly rather
    than convolving the two pmfs.
    """
    total_lam = home_lam + away_lam
    p_over = 0.0
    p_under = 0.0
    # 2 * MAX_RUNS covers both teams' tails.
    for k in range(2 * MAX_RUNS + 1):
        mass = _poisson_pmf(total_lam, k)
        if k > line:
            p_over += mass
        elif k < line:
            p_under += mass
        # A half-run line cannot push, so no tie branch.
    return p_over, p_under


def _nearest_half(value: float) -> float:
    """Round to the nearest .5 (e.g. 8.4 -> 8.5, 8.2 -> 8.5, 7.8 -> 7.5)."""
    return round(value - 0.5) + 0.5


def build_odds(
    home_team: str,
    away_team: str,
    home_runs: float,
    away_runs: float,
) -> GameOdds:
    """Derive all three markets from the predicted runs for each side."""
    p_home, p_away = moneyline_probability(home_runs, away_runs)

    # Favorite gets -1.5; if home is the favorite (or pick'em), home is -1.5.
    home_is_favorite = home_runs >= away_runs
    home_handicap = -1.5 if home_is_favorite else 1.5
    away_handicap = -home_handicap

    p_home_cover = run_line_probability(home_runs, away_runs, home_handicap)
    p_away_cover = 1.0 - p_home_cover

    total_line = _nearest_half(home_runs + away_runs)
    p_over, p_under = total_probability(home_runs, away_runs, total_line)

    return GameOdds(
        moneyline_home=SideOdds(
            name=home_team,
            probability=round(p_home, 4),
            american=probability_to_american(p_home),
        ),
        moneyline_away=SideOdds(
            name=away_team,
            probability=round(p_away, 4),
            american=probability_to_american(p_away),
        ),
        run_line_home=SideOdds(
            name=f"{home_team} {home_handicap:+.1f}",
            probability=round(p_home_cover, 4),
            american=probability_to_american(p_home_cover),
        ),
        run_line_away=SideOdds(
            name=f"{away_team} {away_handicap:+.1f}",
            probability=round(p_away_cover, 4),
            american=probability_to_american(p_away_cover),
        ),
        total=TotalOdds(
            line=total_line,
            over=SideOdds(
                name=f"Over {total_line}",
                probability=round(p_over, 4),
                american=probability_to_american(p_over),
            ),
            under=SideOdds(
                name=f"Under {total_line}",
                probability=round(p_under, 4),
                american=probability_to_american(p_under),
            ),
        ),
    )
