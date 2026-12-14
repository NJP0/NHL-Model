"""The daily run: add yesterday's games from the NHL API, retrain, fill in results, predict today's games,
and write the JSON the web page reads.

    python -m nhl.pipeline              # today (US Eastern date)
    python -m nhl.pipeline 2026-12-15   # a specific date
    python -m nhl.pipeline backfill-closing   # one-off: closing lines for every settled game
"""
import json
import os
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import features as F
from . import model as M
from . import pbp
from . import sources as S
from . import store

ET = ZoneInfo('America/New_York')
LOG_FILE = os.path.join(pbp.ROOT, 'prediction_log.csv')
SITE_DATA = os.path.join(pbp.ROOT, 'docs', 'data')
MODEL_VERSION = 'v3-nhl-xg'
# How a log row was made: 'live' (the daily run, before puck drop) or 'backfill'
# (nhl/backfill.py, after the fact but only from data available before the game).
# Rows from the original hand-kept log leave it blank.
SOURCE = 'live'
OT_HOME = 0.5          # share of OT/shootout games the home team wins
LOG_COLS = ['date', 'home', 'away', 'home_goalie', 'away_goalie', 'home_xg', 'away_xg',
            'home_win_prob', 'away_win_prob', 'home_won', 'home_odds', 'away_odds',
            'game_id', 'home_score', 'away_score', 'result_type', 'total_line',
            'over_prob', 'over_odds', 'under_odds', 'model_version', 'source',
            # Puck line: model chance each team wins by 2+ (covers -1.5), and the book's line
            'home_pl_prob', 'away_pl_prob', 'home_spread', 'home_spread_odds', 'away_spread_odds',
            # DraftKings closing line (last line before puck drop), filled in after the game
            'close_home_odds', 'close_away_odds', 'close_home_spread', 'close_home_spread_odds',
            'close_away_spread_odds', 'close_total_line', 'close_over_odds', 'close_under_odds',
            # Starting goalies: 'confirmed' (announced, via ESPN) or 'projected' (our guess),
            # our recency-based guess, ESPN's listed starter and who actually started (NHL ids)
            'home_goalie_status', 'away_goalie_status', 'home_guess_id', 'away_guess_id',
            'home_espn_id', 'away_espn_id', 'home_starter_id', 'away_starter_id']
ODDS_COLS = ['home_odds', 'away_odds', 'over_odds', 'under_odds', 'home_spread_odds', 'away_spread_odds',
             'close_home_odds', 'close_away_odds', 'close_home_spread_odds', 'close_away_spread_odds',
             'close_over_odds', 'close_under_odds']
# closing-line column -> key in the line dicts from nhl.sources
CLOSE_KEYS = {'close_home_odds': 'home_ml', 'close_away_odds': 'away_ml', 'close_home_spread': 'home_spread',
              'close_home_spread_odds': 'home_spread_odds', 'close_away_spread_odds': 'away_spread_odds',
              'close_total_line': 'total', 'close_over_odds': 'over_odds', 'close_under_odds': 'under_odds'}
ID_COLS = ['home_guess_id', 'away_guess_id', 'home_espn_id', 'away_espn_id', 'home_starter_id', 'away_starter_id']


# ------------------------------------------------------------------ model
class Engine:
    """Everything needed to price a game: trained model, team form, goalie ratings."""

    def __init__(self, cfg=None, teams=None, goalies=None):
        """Uses the stored data tables unless `teams` and `goalies` are given
        (the backfill passes tables cut off before the date it predicts)."""
        self.cfg = cfg or F.Config()
        if teams is None or goalies is None:
            teams, goalies = store.load()
        self.goalies = goalies
        t = F.team_table(teams, self.goalies, self.cfg)
        m = F.matchup_table(t, self.cfg)
        self.model = M.fit(m[m['season'] >= 2010], self.cfg)
        self.form = F.team_form_now(t, self.cfg)
        self.goalie_now = F.goalie_ratings_now(self.goalies, self.cfg)
        self.starters = F.starters(F.goalie_table(self.goalies, self.cfg))
        self.data_through = str(teams['gameDate'].max())

        # Unpack scaler + Poisson GLM into one linear formula: log(xG) = b + w . x
        scaler, glm = self.model[0], self.model[-1]
        w = glm.coef_ / scaler.scale_
        self.w = dict(zip(F.feature_names(self.cfg), w))
        self.b = glm.intercept_ - float(np.dot(w, scaler.mean_))

    def base_eta(self, team, opp, is_home, b2b, opp_b2b):
        """log(expected goals) for `team`, leaving out the two goalie terms."""
        x = {c: self.form.loc[team, c] for c in F.form_cols(self.cfg)}
        x.update({'opp_' + c: self.form.loc[opp, c] for c in F.form_cols(self.cfg)})
        x.update({'is_home': is_home, 'b2b': b2b, 'opp_b2b': opp_b2b})
        return self.b + sum(self.w[k] * v for k, v in x.items())

    def xg(self, base, own_goalie, opp_goalie):
        return float(np.exp(base + self.w['goalie_rating'] * own_goalie
                            + self.w['opp_goalie_rating'] * opp_goalie))

    def rating(self, player_id):
        return float(self.goalie_now.loc[player_id, 'rating']) if player_id in self.goalie_now.index else 0.0

    def goalie_options(self, team, played_yesterday_starter=None, b2b=False, announced=None, roster=None):
        """Goalies to choose from (current roster unless `roster` is given), likely starter first.

        Returns (options, guess_id, espn_id). `announced` is ESPN's listed starter
        ({'name', 'status'}); a confirmed starter goes first, otherwise our recency-based guess does."""
        if roster is None:
            try:
                roster = S.roster_goalies(team)
            except Exception as e:  # roster endpoint down: fall back to recent games
                print(f'roster lookup failed for {team}: {e}')
                roster = []
        if not roster:
            g = self.goalie_now[self.goalie_now['team'] == team]
            roster = list(zip(g.index, g['name']))

        # Recent starts, newest last; add yesterday's starter from the box score
        # in case that game isn't in the data tables yet
        seq = list(self.starters[self.starters['playerTeam'] == team]
                   .sort_values('gameDate').tail(20)['playerId'])
        if played_yesterday_starter and (not seq or seq[-1] != played_yesterday_starter):
            seq.append(played_yesterday_starter)
        # Starts weighted by recency (half-life 6 games): picked the actual starter
        # 65% of the time in Nov-Dec 2026, better than raw counts or "last starter"
        weight = Counter()
        for i, pid in enumerate(seq):
            weight[pid] += 0.5 ** ((len(seq) - 1 - i) / 6)
        last10 = Counter(seq[-10:])
        opts = [{'id': int(pid), 'name': name, 'rating': round(self.rating(pid), 3),
                 'starts_last10': int(last10.get(pid, 0)), 'weight': round(weight.get(pid, 0), 3)}
                for pid, name in roster]

        def score(o):
            # On the second night of a back-to-back, teams usually start the other goalie
            rested = not (b2b and o['id'] == played_yesterday_starter and len(opts) > 1)
            return (rested, o['weight'])

        opts = sorted(opts, key=score, reverse=True)
        guess_id = opts[0]['id'] if opts else None
        for o in opts:
            o['status'] = 'projected' if o['id'] == guess_id else None

        espn = match_goalie(announced['name'], opts) if announced else None
        if announced and espn is None:
            # Not on the roster we know (e.g. just called up): add him if we have his history
            known = self.goalie_now[self.goalie_now['name'].map(S.name_key) == S.name_key(announced['name'])]
            if len(known):
                pid = known.index[-1]
                espn = {'id': int(pid), 'name': announced['name'], 'rating': round(self.rating(pid), 3),
                        'starts_last10': 0, 'weight': 0.0, 'status': None}
                opts.append(espn)
            else:
                print(f'{team}: ESPN starter {announced["name"]} not found on roster')
        if espn is not None:
            if announced['status'] == 'confirmed':
                for o in opts:
                    o['status'] = None
                espn['status'] = 'confirmed'
                opts.remove(espn)
                opts.insert(0, espn)
            elif espn['status'] is None:
                espn['status'] = 'expected'     # ESPN expects him, we don't: shown, not used
        return opts, guess_id, (espn['id'] if espn is not None else None)


# ------------------------------------------------------------------ helpers
def match_goalie(name, opts):
    """The option whose name matches `name` (accents and punctuation ignored), else None.
    Falls back to last name plus first initial, for 'Sam'/'Samuel' style differences."""
    key = S.name_key(name)
    for o in opts:
        if S.name_key(o['name']) == key:
            return o
    parts = (name or '').split()
    if len(parts) < 2:
        return None
    first, last = S.name_key(parts[0])[:1], S.name_key(' '.join(parts[1:]))
    hits = [o for o in opts if len(o['name'].split()) > 1
            and S.name_key(' '.join(o['name'].split()[1:])) == last
            and S.name_key(o['name'])[:1] == first]
    return hits[0] if len(hits) == 1 else None


def et_today():
    return datetime.now(ET).date().isoformat()


def shift(date, days):
    return (datetime.fromisoformat(date) + timedelta(days=days)).date().isoformat()


def load_log():
    if not os.path.exists(LOG_FILE):
        return pd.DataFrame(columns=LOG_COLS)
    log = pd.read_csv(LOG_FILE, dtype={'date': str})
    for c in LOG_COLS:
        if c not in log.columns:
            log[c] = np.nan
    # Text columns: keep them as objects so writing 'OT' into an all-blank column works
    for c in ['home_goalie', 'away_goalie', 'result_type', 'model_version', 'source',
              'home_goalie_status', 'away_goalie_status']:
        log[c] = log[c].astype(object)
    return log[LOG_COLS + [c for c in log.columns if c not in LOG_COLS]]


def save_log(log):
    for c in ['home_won', 'home_score', 'away_score', 'game_id'] + ODDS_COLS + ID_COLS:
        log[c] = pd.to_numeric(log[c], errors='coerce').astype('Int64')
    log.sort_values('date', kind='stable').to_csv(LOG_FILE, index=False)


def update_results(log, today):
    """Fill in final scores for logged games that have finished (OT and shootouts included)."""
    pending = log[log['home_won'].isna() & (log['date'] < today)]
    filled = 0
    for date in sorted(pending['date'].unique()):
        finals = {(g['home'], g['away']): g for g in S.games_on(date) if g['state'] in ('OFF', 'FINAL')}
        for i in pending.index[pending['date'] == date]:
            g = finals.get((log.at[i, 'home'], log.at[i, 'away']))
            if g is None:
                continue
            log.at[i, 'home_score'] = g['home_score']
            log.at[i, 'away_score'] = g['away_score']
            log.at[i, 'result_type'] = g['last_period']
            log.at[i, 'home_won'] = int(g['home_score'] > g['away_score'])
            log.at[i, 'game_id'] = g['id']
            try:   # who actually started, to keep score on the goalie guesses
                st = S.starting_goalies(g['id'])
                log.at[i, 'home_starter_id'] = st.get(g['home'])
                log.at[i, 'away_starter_id'] = st.get(g['away'])
            except Exception as e:
                print(f'no starters for game {g["id"]}: {e!r}')
            filled += 1
    print(f'filled in {filled} results')
    return log


def fill_closing(log, today, days=3):
    """Add DraftKings closing lines to finished games from the last `days` days (all of them if None).

    Also fills the puck-line probabilities for older rows logged before they were saved
    (from the logged expected goals, so they match what the model said at the time).
    """
    miss = log['home_pl_prob'].isna() & log['home_xg'].notna()
    for i in log.index[miss]:
        p = M.game_probs(float(log.at[i, 'home_xg']), float(log.at[i, 'away_xg']), OT_HOME)
        log.at[i, 'home_pl_prob'] = round(p['home_-1.5'], 3)
        log.at[i, 'away_pl_prob'] = round(p['away_-1.5'], 3)

    need = log['home_won'].notna() & log['close_home_odds'].isna() & (log['date'] < today)
    if days is not None:
        need &= log['date'] >= shift(today, -days)
    filled = 0
    for date in sorted(log.loc[need, 'date'].unique()):
        rows = log.index[need & (log['date'] == date)]
        try:
            close = S.espn_closing_odds(date, {(log.at[i, 'home'], log.at[i, 'away']) for i in rows})
        except Exception as e:
            print(f'closing odds lookup failed for {date}: {e!r}')
            continue
        for i in rows:
            line = close.get((log.at[i, 'home'], log.at[i, 'away']))
            if not line or line.get('home_ml') is None:
                continue
            for col, key in CLOSE_KEYS.items():
                log.at[i, col] = line.get(key)
            filled += 1
    print(f'filled in {filled} closing lines')
    return log


def yesterdays_starters(date):
    """{team: starter playerId} for teams that played the day before `date`."""
    out = {}
    for g in S.games_on(shift(date, -1)):
        if g['game_type'] in (2, 3):
            # Every team that played yesterday is on a back-to-back today
            out.setdefault(g['home'], None)
            out.setdefault(g['away'], None)
            try:
                out.update(S.starting_goalies(g['id']))
            except Exception as e:
                print(f'no starters yet for game {g["id"]}: {e!r}')
    return out


def edge_block(prob, odds):
    if odds is None or (isinstance(odds, float) and np.isnan(odds)):
        return None
    return {'odds': int(odds), 'implied': round(M.implied_prob(odds), 4),
            'edge': round(prob - M.implied_prob(odds), 4), 'ev': round(M.ev_per_dollar(prob, odds), 4)}


def write_history(log):
    """docs/data/history.json: the whole log, for the Results view."""
    os.makedirs(SITE_DATA, exist_ok=True)
    hist = log.replace({np.nan: None}).to_dict(orient='records')
    with open(os.path.join(SITE_DATA, 'history.json'), 'w') as f:
        json.dump(hist, f, default=lambda x: None if pd.isna(x) else (x.item() if hasattr(x, 'item') else x))


# ------------------------------------------------------------------ main
def run(date=None):
    today = date or et_today()
    store.update(shift(today, -1))      # add finished games' play-by-play to the data tables
    log = update_results(load_log(), today)
    log = fill_closing(log, today)

    games = [g for g in S.games_on(today) if g['game_type'] in (2, 3)]
    print(f'{len(games)} games on {today}')
    out_games = []
    if games:
        eng = Engine()
        try:
            odds = S.espn_odds(today)
        except Exception as e:
            print(f'odds lookup failed: {e}')
            odds = {}
        prev = yesterdays_starters(today)
        try:
            announced = S.espn_goalies(today)
        except Exception as e:
            print(f'starting goalie lookup failed: {e}')
            announced = {}

        for g in games:
            h, a = g['home'], g['away']
            if h not in eng.form.index or a not in eng.form.index:
                print(f'skipping {a}@{h}: no team data')
                continue
            hb2b, ab2b = int(h in prev), int(a in prev)
            ann = announced.get((h, a), {})
            hopts, hguess, hespn = eng.goalie_options(h, prev.get(h), hb2b, ann.get(h))
            aopts, aguess, aespn = eng.goalie_options(a, prev.get(a), ab2b, ann.get(a))
            hg = hopts[0] if hopts else {'id': None, 'name': 'Unknown', 'rating': 0.0}
            ag = aopts[0] if aopts else {'id': None, 'name': 'Unknown', 'rating': 0.0}

            base_h = eng.base_eta(h, a, 1, hb2b, ab2b)
            base_a = eng.base_eta(a, h, 0, ab2b, hb2b)
            hxg, axg = eng.xg(base_h, hg['rating'], ag['rating']), eng.xg(base_a, ag['rating'], hg['rating'])
            o = odds.get((h, a), {})
            p = M.game_probs(hxg, axg, OT_HOME, o.get('total') or 5.5)

            out_games.append({
                'id': g['id'], 'start_utc': g['start_utc'], 'state': g['state'],
                'home_score': g['home_score'], 'away_score': g['away_score'],
                'home': {'abbr': h, 'b2b': hb2b, 'goalies': hopts,
                         'form': {k: round(float(eng.form.loc[h, k]), 3) for k in F.form_cols(eng.cfg)}},
                'away': {'abbr': a, 'b2b': ab2b, 'goalies': aopts,
                         'form': {k: round(float(eng.form.loc[a, k]), 3) for k in F.form_cols(eng.cfg)}},
                'base_home': base_h, 'base_away': base_a,
                'odds': o or None,
                'projected': {'home_xg': round(hxg, 3), 'away_xg': round(axg, 3),
                              'home_win': round(p['home_win'], 4), 'away_win': round(p['away_win'], 4),
                              'home_edge': edge_block(p['home_win'], o.get('home_ml')),
                              'away_edge': edge_block(p['away_win'], o.get('away_ml'))},
            })

            # Log (or refresh) the pre-game prediction; once a game starts its row is frozen
            if g['state'] in ('FUT', 'PRE'):
                row = {'date': today, 'home': h, 'away': a, 'home_goalie': hg['name'], 'away_goalie': ag['name'],
                       'home_xg': round(hxg, 2), 'away_xg': round(axg, 2),
                       'home_win_prob': round(p['home_win'], 3), 'away_win_prob': round(p['away_win'], 3),
                       'home_won': np.nan, 'home_odds': o.get('home_ml'), 'away_odds': o.get('away_ml'),
                       'game_id': g['id'], 'total_line': o.get('total'), 'over_prob': round(p['over'], 3),
                       'over_odds': o.get('over_odds'), 'under_odds': o.get('under_odds'),
                       'model_version': MODEL_VERSION, 'source': SOURCE,
                       'home_pl_prob': round(p['home_-1.5'], 3), 'away_pl_prob': round(p['away_-1.5'], 3),
                       'home_spread': o.get('home_spread'), 'home_spread_odds': o.get('home_spread_odds'),
                       'away_spread_odds': o.get('away_spread_odds'),
                       'home_goalie_status': hg.get('status') or 'projected',
                       'away_goalie_status': ag.get('status') or 'projected',
                       'home_guess_id': hguess, 'away_guess_id': aguess,
                       'home_espn_id': hespn, 'away_espn_id': aespn}
                log = log[~((log['date'] == today) & (log['home'] == h) & (log['away'] == a))]
                log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)

        meta = {'w_goalie': eng.w['goalie_rating'], 'w_opp_goalie': eng.w['opp_goalie_rating'],
                'data_through': eng.data_through}
    else:
        meta = {}

    save_log(log)
    os.makedirs(SITE_DATA, exist_ok=True)
    today_json = {'date': today, 'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                  'model_version': MODEL_VERSION, 'ot_home': OT_HOME, 'max_goals': M.MAX_GOALS,
                  **meta, 'games': out_games}
    with open(os.path.join(SITE_DATA, 'today.json'), 'w') as f:
        json.dump(today_json, f, indent=1, default=lambda x: None if pd.isna(x) else x)
    write_history(log)
    print(f'wrote {len(out_games)} games to docs/data/today.json')


def backfill_scores(log):
    """Final scores for settled rows logged before scores were saved (puck lines and totals need them)."""
    need = log['home_won'].notna() & log['home_score'].isna()
    for date in sorted(log.loc[need, 'date'].unique()):
        finals = {(g['home'], g['away']): g for g in S.games_on(date) if g['state'] in ('OFF', 'FINAL')}
        for i in log.index[need & (log['date'] == date)]:
            g = finals.get((log.at[i, 'home'], log.at[i, 'away']))
            if g is not None:
                log.at[i, 'home_score'], log.at[i, 'away_score'] = g['home_score'], g['away_score']
                log.at[i, 'result_type'], log.at[i, 'game_id'] = g['last_period'], g['id']
    return log


def backfill_closing():
    """One-off: closing lines, final scores and puck-line probabilities for every settled game in the log."""
    log = fill_closing(backfill_scores(load_log()), et_today(), days=None)
    save_log(log)
    write_history(log)


if __name__ == '__main__':
    if sys.argv[1:] == ['backfill-closing']:
        backfill_closing()
    else:
        run(sys.argv[1] if len(sys.argv) > 1 else None)
