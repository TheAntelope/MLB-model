# MLB Score Predictor

Hourly MLB final-score predictions served from AWS Lambda + API Gateway.
A Discord bot calls the API to get the day's slate.

## What it does

1. **Hourly EventBridge schedule** runs from 8am–10pm Eastern, year-round (extra
   off-season runs are no-ops).
2. The scheduler Lambda pulls today's slate from `statsapi.mlb.com`, fetches each
   probable pitcher's season ERA, computes each team's bullpen ERA from active
   rosters, and reads team batting OPS / runs-per-game.
3. The score model produces an expected runs total per team using a multiplicative
   blend of starter ERA, bullpen ERA, and offensive OPS, anchored to league
   averages with a small home-field bonus.
4. Results are written to S3 (`predictions/latest.json` and a dated archive).
5. The API Lambda reads from S3 and returns JSON to the bot.

## Repository layout

```
src/mlb_model/
  mlb_api.py        # Public statsapi.mlb.com client
  predictor.py      # Score model (testable, no I/O)
  odds.py           # Model-implied moneyline / run line / total
  pipeline.py       # Orchestration: fetch -> predict
  storage.py        # S3 cache (lazy boto3 import)
  handlers/api.py   # Lambda for API Gateway
  handlers/scheduler.py  # Lambda for EventBridge
  cli.py            # Local CLI: python -m mlb_model.cli
infrastructure/
  template.yaml     # SAM (CloudFormation) stack
  samconfig.toml    # Default deploy parameters
tests/              # Unit tests (no AWS, no network)
```

## Local development

```bash
python -m pip install -r requirements-dev.txt
PYTHONPATH=src python -m pytest tests/ -v
PYTHONPATH=src python -m mlb_model.cli --date 2026-05-03
```

## Deploy from your desktop

Prerequisites: AWS CLI configured (`aws configure`) and SAM CLI installed
(`brew install aws-sam-cli` or equivalent).

```bash
cd infrastructure
sam build --use-container        # builds the function with Linux deps
sam deploy --guided              # first time only; saves answers
```

`sam deploy` prints stack outputs at the end. The one you give the Discord bot is
`PredictionsUrl`, e.g.:

```
https://abc123xyz.execute-api.us-east-1.amazonaws.com/prod/predictions
```

Subsequent deploys are just `sam build && sam deploy`.

## API

| Method | Path                       | Returns                                          |
|--------|----------------------------|--------------------------------------------------|
| GET    | `/predictions`             | Latest cached predictions for today (US Eastern) |
| GET    | `/predictions/{YYYY-MM-DD}`| Archived predictions for that date               |
| GET    | `/health`                  | `{"ok": true}`                                   |

Response shape:

```json
{
  "generated_at": "2026-05-03T15:00:00+00:00",
  "date": "2026-05-03",
  "count": 15,
  "games": [
    {
      "game_pk": 778231,
      "game_date": "2026-05-03T17:05:00Z",
      "venue": "Yankee Stadium",
      "home": {
        "team_id": 147,
        "team_name": "New York Yankees",
        "expected_runs": 4.82,
        "starter_era": 3.41,
        "bullpen_era": 3.55,
        "team_ops": 0.745
      },
      "away": { "...": "..." },
      "predicted_total": 8.91,
      "predicted_winner": "New York Yankees",
      "odds": {
        "moneyline": {
          "home": {"name": "New York Yankees", "probability": 0.5612, "american": -130},
          "away": {"name": "Boston Red Sox",   "probability": 0.4388, "american":  130}
        },
        "run_line": {
          "home": {"name": "New York Yankees -1.5", "probability": 0.3421, "american":  190},
          "away": {"name": "Boston Red Sox +1.5",   "probability": 0.6579, "american": -190}
        },
        "total": {
          "line": 8.5,
          "over":  {"name": "Over 8.5",  "probability": 0.5421, "american": -120},
          "under": {"name": "Under 8.5", "probability": 0.4579, "american":  120}
        }
      }
    }
  ]
}
```

The three markets are **model-implied fair odds**, not live sportsbook prices.
We treat each team's predicted runs as the mean of a Poisson distribution and
price the joint distribution: moneyline from `P(H > A)`, run line from
`P(H ± 1.5 > A)`, and totals from `Pois(home_runs + away_runs)` against the
nearest half-run line. American prices are vig-free — add a hold of your
choice if you need book-style numbers.

## How the model works

For each team in a matchup:

```
expected_runs = LEAGUE_AVG_RPG
              * (opp_blended_era / LEAGUE_AVG_ERA)   # pitching strength
              * (own_team_ops    / LEAGUE_AVG_OPS)   # offense strength
              + home_bonus
```

Where `opp_blended_era` weights the starting pitcher's ERA across an expected
~5.2 IP and the bullpen's ERA across the remaining innings. League constants are
defined in `predictor.py` and easy to retune each season.

The predictor is intentionally a pure-function domain model: it's fast,
testable, and easy to swap for a trained ML regressor behind the same interface
once you have enough labeled history.

## Cost

- Scheduler Lambda runs ~16x/day. At 1 GB / ~30s per invocation that is well
  under the AWS free tier.
- API Lambda is sub-second on a cache hit.
- S3 stores < 1 MB/day with a 30-day lifecycle rule.

Expected total: pennies per month outside the free tier.
