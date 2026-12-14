"""Fill gaps in prediction_log.csv with the predictions the daily run would have made.

    python -m nhl.backfill 2026-11-20 2026-12-13

For each date, the model is trained and every input is built only from games played
*before* that date, exactly as the live run would have seen it the morning of:

- team form, goalie ratings and the Poisson model: data tables cut off before the date
- back-to-backs and the night-before starters: the previous day's games in those tables
- projected starters: the same recency-weighted guess the live run makes, choosing from
  goalies who have played for the team this season (the roster API only shows today's roster)
- odds: DraftKings closing lines from ESPN's game summaries (the last line before puck drop,
  which is also what the live log keeps)

Rows are written with source='backfill' so they can be told apart from live ones. A game
that already has a row in the log is left alone, and re-running replaces earlier backfill rows.
Results are filled in for finished games; unfinished ones are picked up by the daily run.
"""
import sys
from datetime import date as Date, timedelta

import numpy as np
import pandas as pd

from . import model as M
from . import pipeline as P
from . import sources as S
from . import store

SOURCE = 'backfill'
ESPN_SUMMARY = 'https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/summary'


def closing_odds(date):
    """{(home, away): odds} of DraftKings closing lines for a past date, from ESPN game summaries."""
    board = S._get(S.ESPN, params={'dates': date.replace('-', '')})
    out = {}
    for ev in board.get('events', []):
        c = ev['competitions'][0]
        teams = {x['homeAway']: S.ESPN_FIX.get(x['team']['abbreviation'], x['team']['abbreviation'])
                 for x in c['competitors']}
        try:
            pc = S._get(ESPN_SUMMARY, params={'event': ev['id']}).get('pickcenter') or []
        except Exception as e:
            print(f'  no odds for {teams.get("away")}@{teams.get("home")}: {e!r}')
            continue
        dk = next((p for p in pc if (p.get('provider') or {}).get('name') == 'DraftKings'), pc[0] if pc else None)
        if not dk:
            continue
        home, away = dk.get('homeTeamOdds') or {}, dk.get('awayTeamOdds') or {}
        out[(teams['home'], teams['away'])] = {
            'home_ml': S._num(home.get('moneyLine')), 'away_ml': S._num(away.get('moneyLine')),
            'total': S._num(dk.get('overUnder')),
            'over_odds': S._num(dk.get('overOdds')), 'under_odds': S._num(dk.get('underOdds')),
        }
    return out


def _int_date(d):
    return int(d.replace('-', ''))


def predict_date(day, teams, goalies, logged):
    """Log rows for every regular-season/playoff game on `day`, using only data from before it."""
    cut = _int_date(day)
    t_before, g_before = teams[teams['gameDate'] < cut], goalies[goalies['gameDate'] < cut]
    games = [g for g in S.games_on(day) if g['game_type'] in (2, 3)]
    games = [g for g in games if (day, g['home'], g['away']) not in logged]
    if not games:
        return []

    eng = P.Engine(teams=t_before, goalies=g_before)
    assert int(eng.data_through) < cut, 'backfill would use games from the day it predicts'
    # Closing lines (moneyline, puck line, total) for finished games; the older summary
    # format covers any game ESPN hasn't marked finished yet
    odds = S.espn_closing_odds(day)
    for k, v in closing_odds(day).items():
        odds.setdefault(k, v)

    # Teams that played the day before are on a back-to-back; their starter comes from the data
    yday = _int_date(P.shift(day, -1))
    prev = {}
    for _, r in t_before[t_before['gameDate'] == yday].iterrows():
        prev[r['playerTeam']] = None
    st = g_before[(g_before['gameDate'] == yday) & (g_before['started'] == 1)]
    prev.update(dict(zip(st['playerTeam'], st['playerId'])))

    # Goalies who have played for each team this season, as the roster to choose from
    season = int(t_before['season'].max())
    this_season = g_before[g_before['season'] == season].sort_values('gameDate')
    last_team = this_season.groupby('playerId').agg(team=('playerTeam', 'last'), name=('name', 'last'))

    rows = []
    for g in games:
        h, a = g['home'], g['away']
        if h not in eng.form.index or a not in eng.form.index:
            print(f'  skipping {a}@{h}: no team data')
            continue
        hb2b, ab2b = int(h in prev), int(a in prev)
        roster = lambda team: list(last_team[last_team['team'] == team]['name'].items())
        # ESPN's announced starters aren't kept after the game, so the backfill uses our guess
        hopts, hguess, _ = eng.goalie_options(h, prev.get(h), hb2b, roster=roster(h))
        aopts, aguess, _ = eng.goalie_options(a, prev.get(a), ab2b, roster=roster(a))
        hg = hopts[0] if hopts else {'name': 'Unknown', 'rating': 0.0}
        ag = aopts[0] if aopts else {'name': 'Unknown', 'rating': 0.0}

        base_h = eng.base_eta(h, a, 1, hb2b, ab2b)
        base_a = eng.base_eta(a, h, 0, ab2b, hb2b)
        hxg, axg = eng.xg(base_h, hg['rating'], ag['rating']), eng.xg(base_a, ag['rating'], hg['rating'])
        o = odds.get((h, a), {})
        p = M.game_probs(hxg, axg, P.OT_HOME, o.get('total') or 5.5)

        done = g['state'] in ('OFF', 'FINAL')
        started = {}
        if done:   # who actually started, to keep score on the goalie guesses (as the daily run does)
            try:
                started = S.starting_goalies(g['id'])
            except Exception as e:
                print(f'  no starters for game {g["id"]}: {e!r}')
        rows.append({
            'date': day, 'home': h, 'away': a, 'home_goalie': hg['name'], 'away_goalie': ag['name'],
            'home_xg': round(hxg, 2), 'away_xg': round(axg, 2),
            'home_win_prob': round(p['home_win'], 3), 'away_win_prob': round(p['away_win'], 3),
            'home_won': int(g['home_score'] > g['away_score']) if done else np.nan,
            'home_odds': o.get('home_ml'), 'away_odds': o.get('away_ml'), 'game_id': g['id'],
            'home_score': g['home_score'] if done else np.nan,
            'away_score': g['away_score'] if done else np.nan,
            'result_type': g['last_period'] if done else np.nan,
            'total_line': o.get('total'), 'over_prob': round(p['over'], 3),
            'over_odds': o.get('over_odds'), 'under_odds': o.get('under_odds'),
            'model_version': P.MODEL_VERSION, 'source': SOURCE,
            'home_pl_prob': round(p['home_-1.5'], 3), 'away_pl_prob': round(p['away_-1.5'], 3),
            'home_spread': o.get('home_spread'), 'home_spread_odds': o.get('home_spread_odds'),
            'away_spread_odds': o.get('away_spread_odds'),
            # The odds used are already the closing line, so the closing columns match them
            **({col: o.get(key) for col, key in P.CLOSE_KEYS.items()} if done and o else {}),
            'home_goalie_status': 'projected', 'away_goalie_status': 'projected',
            'home_guess_id': hguess, 'away_guess_id': aguess,
            'home_starter_id': started.get(h), 'away_starter_id': started.get(a),
        })
    return rows


def run(start, end):
    teams, goalies = store.load()
    log = P.load_log()
    log = log[log['source'] != SOURCE]          # re-running replaces earlier backfill rows
    logged = set(zip(log['date'], log['home'], log['away']))
    new = []
    d, last = Date.fromisoformat(start), Date.fromisoformat(end)
    while d <= last:
        rows = predict_date(d.isoformat(), teams, goalies, logged)
        with_odds = sum(r['home_odds'] is not None and not pd.isna(r['home_odds']) for r in rows)
        print(f'{d}: {len(rows)} games backfilled, {with_odds} with odds')
        new += rows
        d += timedelta(days=1)
    if new:
        log = pd.concat([log, pd.DataFrame(new)], ignore_index=True)
    P.save_log(log)
    P.write_history(log)
    print(f'added {len(new)} backfilled rows to {P.LOG_FILE}')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    run(sys.argv[1], sys.argv[2])
