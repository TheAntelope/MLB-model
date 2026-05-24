"""Client for the public MLB Stats API (statsapi.mlb.com).

Endpoints used:
  GET /api/v1/schedule
  GET /api/v1/teams/{teamId}/stats
  GET /api/v1/teams/{teamId}/roster
  GET /api/v1/people/{personId}/stats
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import requests

LOG = logging.getLogger(__name__)

BASE_URL = "https://statsapi.mlb.com/api/v1"
SPORT_ID_MLB = 1
TIMEOUT = 10


@dataclass
class PitcherStats:
    person_id: int
    full_name: str
    era: float | None = None
    whip: float | None = None
    innings_pitched: float | None = None


@dataclass
class TeamBattingStats:
    team_id: int
    runs_per_game: float | None = None
    ops: float | None = None
    avg: float | None = None
    games_played: int | None = None


@dataclass
class TeamPitchingStats:
    team_id: int
    team_era: float | None = None
    bullpen_era: float | None = None
    whip: float | None = None


@dataclass
class GameMatchup:
    game_pk: int
    game_date: str
    status: str
    home_team_id: int
    home_team_name: str
    away_team_id: int
    away_team_name: str
    home_probable_pitcher: PitcherStats | None = None
    away_probable_pitcher: PitcherStats | None = None
    venue: str = ""


@dataclass
class TeamContext:
    """Per-team aggregate context the model needs at predict time."""

    team_id: int
    batting: TeamBattingStats
    pitching: TeamPitchingStats
    starter: PitcherStats | None = None
    history: list[Any] = field(default_factory=list)


class MlbStatsClient:
    """Thin wrapper around the public MLB Stats API."""

    def __init__(self, base_url: str = BASE_URL, session: requests.Session | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        resp = self.session.get(url, params=params, timeout=TIMEOUT)
        resp.raise_for_status()
        return resp.json()

    def schedule(self, on_date: date) -> list[GameMatchup]:
        """Return all MLB matchups scheduled for a given date.

        Probable pitchers are hydrated when known. Stats for those pitchers
        are NOT fetched here — call enrich_pitcher_stats separately so the
        caller can batch / cache.
        """
        params = {
            "sportId": SPORT_ID_MLB,
            "date": on_date.isoformat(),
            "hydrate": "probablePitcher,team,venue",
        }
        data = self._get("/schedule", params=params)
        matchups: list[GameMatchup] = []
        for day in data.get("dates", []):
            for game in day.get("games", []):
                teams = game.get("teams", {})
                home = teams.get("home", {})
                away = teams.get("away", {})

                def make_pitcher(t: dict[str, Any]) -> PitcherStats | None:
                    pp = t.get("probablePitcher")
                    if not pp:
                        return None
                    return PitcherStats(
                        person_id=pp["id"],
                        full_name=pp.get("fullName", ""),
                    )

                matchups.append(
                    GameMatchup(
                        game_pk=game["gamePk"],
                        game_date=game.get("gameDate", on_date.isoformat()),
                        status=game.get("status", {}).get("abstractGameState", ""),
                        home_team_id=home["team"]["id"],
                        home_team_name=home["team"].get("name", ""),
                        away_team_id=away["team"]["id"],
                        away_team_name=away["team"].get("name", ""),
                        home_probable_pitcher=make_pitcher(home),
                        away_probable_pitcher=make_pitcher(away),
                        venue=game.get("venue", {}).get("name", ""),
                    )
                )
        return matchups

    def pitcher_season_stats(self, person_id: int, season: int) -> PitcherStats | None:
        params = {"stats": "season", "group": "pitching", "season": season}
        data = self._get(f"/people/{person_id}/stats", params=params)
        stats_groups = data.get("stats") or []
        if not stats_groups or not stats_groups[0].get("splits"):
            return None
        split = stats_groups[0]["splits"][0]
        s = split.get("stat", {})
        return PitcherStats(
            person_id=person_id,
            full_name=split.get("player", {}).get("fullName", ""),
            era=_to_float(s.get("era")),
            whip=_to_float(s.get("whip")),
            innings_pitched=_to_float(s.get("inningsPitched")),
        )

    def team_batting_stats(self, team_id: int, season: int) -> TeamBattingStats:
        params = {"stats": "season", "group": "hitting", "season": season}
        data = self._get(f"/teams/{team_id}/stats", params=params)
        s = _first_split_stat(data)
        runs = _to_float(s.get("runs"))
        games = _to_int(s.get("gamesPlayed"))
        rpg = (runs / games) if (runs is not None and games) else None
        return TeamBattingStats(
            team_id=team_id,
            runs_per_game=rpg,
            ops=_to_float(s.get("ops")),
            avg=_to_float(s.get("avg")),
            games_played=games,
        )

    def team_pitching_stats(self, team_id: int, season: int) -> TeamPitchingStats:
        """Team-level season pitching numbers (combined SP+RP)."""
        params = {"stats": "season", "group": "pitching", "season": season}
        data = self._get(f"/teams/{team_id}/stats", params=params)
        s = _first_split_stat(data)
        return TeamPitchingStats(
            team_id=team_id,
            team_era=_to_float(s.get("era")),
            whip=_to_float(s.get("whip")),
            # bullpen ERA gets filled in separately; team_era is a fallback
            bullpen_era=_to_float(s.get("era")),
        )

    def team_bullpen_era(self, team_id: int, season: int) -> float | None:
        """Aggregate bullpen ERA by summing reliever stats from the active roster.

        The MLB API doesn't expose a bullpen-only stat split, so we fetch the
        active roster, identify pitchers whose role is "Relief Pitcher", and
        weight their season ERA by innings pitched.
        """
        try:
            roster = self._get(
                f"/teams/{team_id}/roster",
                params={"rosterType": "active"},
            )
        except requests.RequestException:
            LOG.warning("roster fetch failed for team %s", team_id)
            return None

        total_er = 0.0
        total_ip = 0.0
        for entry in roster.get("roster", []):
            position = entry.get("position", {}).get("abbreviation", "")
            if position != "P":
                continue
            person_id = entry.get("person", {}).get("id")
            if person_id is None:
                continue
            try:
                stats = self._get(
                    f"/people/{person_id}/stats",
                    params={
                        "stats": "season",
                        "group": "pitching",
                        "season": season,
                    },
                )
            except requests.RequestException:
                continue
            split = _first_split_stat({"stats": stats.get("stats", [])})
            games_started = _to_int(split.get("gamesStarted")) or 0
            games_pitched = _to_int(split.get("gamesPitched")) or 0
            if games_pitched == 0:
                continue
            # Heuristic: a reliever has more appearances than starts and a
            # starts-to-appearances ratio < 0.5. Pure starters have ratio ~1.
            if games_started / max(games_pitched, 1) >= 0.5:
                continue
            ip = _to_float(split.get("inningsPitched")) or 0.0
            era = _to_float(split.get("era"))
            if era is None or ip <= 0:
                continue
            total_er += era * ip / 9.0
            total_ip += ip

        if total_ip <= 0:
            return None
        return round((total_er * 9.0) / total_ip, 3)


def _first_split_stat(payload: dict[str, Any]) -> dict[str, Any]:
    groups = payload.get("stats") or []
    if not groups:
        return {}
    splits = groups[0].get("splits") or []
    if not splits:
        return {}
    return splits[0].get("stat", {}) or {}


def _to_float(value: Any) -> float | None:
    if value is None or value == "" or value == "-.--":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
