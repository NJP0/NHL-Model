# NHL Model

Predicts NHL scores and win probabilities with a Poisson goals model, compares them with
sportsbook odds, and publishes the results to a web page every day. Nothing has to be
downloaded or typed in by hand.

## What runs each day

A GitHub Actions workflow (`.github/workflows/daily.yml`) runs in the morning, mid-afternoon,
four times around 5 to 7:30 pm Eastern (so that at least two runs are due in the hour before
the 7 pm puck drops in both standard and daylight time) and once before the 10 pm West Coast
games. Each run:

1. **Adds yesterday's games:** it downloads their play-by-play from the NHL's free API,
   scores every shot with this project's own expected-goals model, and appends the results
   to `data/team_games.csv` and `data/goalie_games.csv`.
2. **Retrains the model** on every game since 2010-11.
3. **Fills in results** for logged games from the NHL API, including OT and shootout winners.
4. **Predicts today's games.** It finds back-to-backs from yesterday's schedule, projects
   each starting goalie and pulls DraftKings moneyline, puck line and total odds from ESPN.
   Once a starter is **confirmed** (ESPN's scoreboard marks its probable goalie "Confirmed"
   when the team or beat reporters announce it), that goalie replaces our guess. Starters
   are usually confirmed after the morning skate, so the afternoon and early-evening runs
   pick them up.
   ESPN's earlier "Expected" goalie is shown and logged but not used yet.
5. **Saves everything:** it appends to `prediction_log.csv` and writes
   `docs/data/today.json` and `docs/data/history.json`. The web page in `docs/` reads
   these files.

A game's row in the log keeps updating until puck drop, then stays fixed. The log records
the prediction made with the last odds and goalies before the game. Goalie columns:
`*_goalie_status` (`confirmed` or `projected`), `*_guess_id` (our recency-based guess),
`*_espn_id` (ESPN's listed starter) and `*_starter_id` (who actually started), all NHL
player ids, so the accuracy of each can be checked.

If newer commits on `main` conflict with a run's output, the run fails with a red X and a
"Predictions not saved" error, and nothing is pushed. Re-run the workflow to predict again.

The log saves the moneyline, puck line (DraftKings line and odds, plus the model's chance
each team wins by 2+) and total. After a game ends, the next run adds DraftKings' **closing
line** for all three markets from ESPN's game summary. To fill closing lines and final
scores for games logged before this existed, run the workflow by hand with
"backfill closing lines" ticked (or `python -m nhl.pipeline backfill-closing`).

## The web page

`docs/index.html` is served by GitHub Pages:

- **Today:** one card per game, showing expected goals, win probabilities, fair odds and the
  most likely score. Each bet (ML, puck line, over/under) shows its model probability,
  break-even probability, edge and EV per $1. Bets at or above your edge threshold are
  highlighted.
- **Goalie dropdowns:** each goalie is labeled Confirmed (announced starter) or Projected
  (our guess, right about 65% of the time). When ESPN expects a different goalie, the card
  says so. Pick any goalie and every number recalculates instantly. Your pick is remembered
  on that device until that team's starter is confirmed.
- **Results:** pick record, profit from betting every model favorite, profit from value
  bets at your edge threshold, calibration, a cumulative profit chart and recent games.
  **Against the closing line** compares the model's log loss with the no-vig closing
  line for moneyline, puck line and total, and shows how often value bets got a better
  price than the close and their average closing-line value (CLV).

## Data: all from the NHL API

No third-party stats site is needed. `nhl/pbp.py` pulls play-by-play for every game, which
records each shot's location, shot type, manpower situation and the goalie in net.

- **Expected goals (`nhl/xg.py`, saved as `models/xg.joblib`):** a gradient-boosted model
  trained on 1.67 million unblocked shots from 2010-11 to now. It uses distance, angle,
  shot type, skaters on each side, empty net, rebounds and rush plays. The NHL changed how it
  records shot locations in 2022-23, so the model also has a recording-era flag. On games
  it never saw: AUC 0.786, and predicted goals within about 5% of actual goals in every
  season.
- **Checked against MoneyPuck:** goals and shots on goal match game for game. Team xG
  correlates 0.85 per game and 0.90 for full-season team averages.
- **Starters** are the goalie in net for the first shot each team faced.

## Model (v3)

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
| Original (MoneyPuck data, 10-game average, 30-game goalie window, trained on seasons before 2023) | 0.6654 | 59.5% |
| v2 (MoneyPuck data, 16-game half-life weighted form, 60-game goalie window) | 0.6600 | 60.2% |
| **v3 (same settings as v2, NHL API data and own xG)** | **0.6600** | **60.1%** |

These didn't help and were left out: Corsi, score- and venue-adjusted xG, log-scaled
features, different goalie windows and shrinkage, and other form half-lives.

## Backfilled days

`python -m nhl.backfill START END` adds the predictions the daily run would have made on days it
missed. For each date the model is retrained, and team form, goalie ratings, back-to-backs and the
projected starters are built, only from games played before that date. Odds are DraftKings closing
lines from ESPN. Rerunning it with the live run's data for 2026-12-14 reproduces the live log
exactly. These rows have `source` = `backfill` in `prediction_log.csv` (live rows say `live`;
the original hand-kept rows leave it blank). The Results page tags them and has a checkbox to
leave them out. Nov 20 to Dec 13, 2026 is backfilled this way.

## Run it yourself

```bash
pip install -r requirements.txt
python -m nhl.pipeline               # today's games (US Eastern date)
python -m nhl.pipeline 2026-12-15    # a specific date
python -m nhl.backtest               # compare model settings
python -m nhl.backfill 2026-11-20 2026-12-13  # fill days the daily run missed (see below)
python -m nhl.pbp backfill 2010 2026 # re-download all play-by-play (~12 min, only needed to retrain xG)
python -m nhl.xg train               # retrain the expected-goals model
python -m nhl.store build            # rebuild the data tables from the downloaded play-by-play
cd docs && python -m http.server     # view the page at http://localhost:8000
```

## Files

| Path | What it is |
|---|---|
| `nhl/pbp.py` | NHL play-by-play download and parsing (shots, goalies) |
| `nhl/xg.py` | Expected-goals model |
| `nhl/store.py` | Builds and updates `data/team_games.csv` and `data/goalie_games.csv` |
| `models/xg.joblib` | The trained xG model (load it with the pinned scikit-learn version) |
| `nhl/features.py` | Team form, rest days and goalie ratings |
| `nhl/model.py` | Poisson model, score grid and odds math |
| `nhl/sources.py` | NHL API (schedule, results, rosters, starters) and ESPN odds |
| `nhl/pipeline.py` | The daily run |
| `nhl/backtest.py` | Walk-forward backtest |
| `nhl/backfill.py` | Fills missed days in the log from pre-game data only |
| `docs/` | The web page and the JSON it reads |
| `prediction_log.csv` | Every logged prediction and result (your original log is kept as is) |
| `legacy/` | The original MoneyPuck-based scripts, for reference |
