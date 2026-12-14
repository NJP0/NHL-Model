# NHL Model

Predicts NHL scores and win probabilities with a Poisson goals model, compares them with
sportsbook odds, and publishes the results to a web page every day. Nothing has to be
downloaded or typed in by hand.

## What runs each day

A GitHub Actions workflow (`.github/workflows/daily.yml`) runs at 10 am, 4 pm and 6:30 pm
Eastern. Each run:

1. **Downloads the data:** MoneyPuck team game-by-game (`all_teams.csv`) and goalie
   game-by-game files (2008 to now).
2. **Retrains the model** on every regular-season game since 2010.
3. **Fills in results** for logged games from the NHL API, including OT and shootout winners.
4. **Predicts today's games.** It finds back-to-backs from yesterday's schedule, projects
   each starting goalie and pulls DraftKings moneyline, puck line and total odds from ESPN.
5. **Saves everything:** it appends to `prediction_log.csv` and writes
   `docs/data/today.json` and `docs/data/history.json`. The web page in `docs/` reads
   these files.

A game's row in the log keeps updating until puck drop, then stays fixed. The log records
the prediction made with the last odds and projected goalies before the game.

## The web page

`docs/index.html` is served by GitHub Pages:

- **Today:** one card per game, showing expected goals, win probabilities, fair odds and the
  most likely score. Each bet (ML, puck line, over/under) shows its model probability,
  break-even probability, edge and EV per $1. Bets at or above your edge threshold are
  highlighted.
- **Goalie dropdowns:** projected starters are a guess, right about 65% of the time. When
  the real starter is announced, pick them and every number recalculates instantly. Your
  pick is remembered on that device.
- **Results:** pick record, profit from betting every model favorite, profit from value
  bets at your edge threshold, calibration, a cumulative profit chart and recent games.

## Model (v2)

Each team's goals in a game are modeled with a Poisson regression on:

- Team form: an **exponentially weighted** average (16-game half-life) of xGF, xGA, GF, GA,
  SOGF and SOGA, for the team and its opponent
- Home ice, and a back-to-back flag for each team
- Each starting goalie's GSAx per 100 shots over their last 60 games, shrunk toward
  average with 500 phantom shots

Win probability comes from the grid of possible scores, with regulation ties split 50/50
for OT. The puck line and total use the same grid.

### Backtest (`python -m nhl.backtest`)

Walk-forward test: each season is predicted using a model trained only on earlier seasons.
The scores are home-win log loss (lower is better; a coin flip scores 0.693) and accuracy.
The test covers games decided in regulation or OT across 2022-23 to 2026-27.

| Version | Log loss | Accuracy |
|---|---|---|
| Original (10-game average, 30-game goalie window, trained on seasons before 2023) | 0.6654 | 59.5% |
| **v2 (16-game half-life weighted form, 60-game goalie window, retrained daily)** | **0.6600** | **60.2%** |

These didn't help and were left out: Corsi, score- and venue-adjusted xG, log-scaled
features, and different goalie shrinkage.

## Run it yourself

```bash
pip install -r requirements.txt
python -m nhl.pipeline               # today's games (US Eastern date)
python -m nhl.pipeline 2026-12-15    # a specific date
python -m nhl.backtest               # compare model settings
cd docs && python -m http.server     # view the page at http://localhost:8000
```

## Files

| Path | What it is |
|---|---|
| `nhl/data.py` | MoneyPuck downloads, cached in `data/raw/` (not committed) |
| `nhl/features.py` | Team form, rest days and goalie ratings |
| `nhl/model.py` | Poisson model, score grid and odds math |
| `nhl/sources.py` | NHL API (schedule, results, rosters, starters) and ESPN odds |
| `nhl/pipeline.py` | The daily run |
| `nhl/backtest.py` | Walk-forward backtest |
| `docs/` | The web page and the JSON it reads |
| `prediction_log.csv` | Every logged prediction and result (your original log is kept as is) |
| `legacy/` | The original scripts, for reference |

Data from [MoneyPuck.com](https://moneypuck.com), free for non-commercial use with credit.
