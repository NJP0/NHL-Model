"""Download NHL play-by-play and turn it into shots, team-game and goalie-game tables.

Everything comes from the NHL's free public API (api-web.nhle.com).

    python -m nhl.pbp backfill 2010 2026   # one-time: download whole seasons
    python -m nhl.pbp update               # daily: add games finished since the last update
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor


import numpy as np
import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
RAW = os.path.join(DATA, 'raw')               # shot-level files (local only, large)
TEAM_GAMES = os.path.join(DATA, 'team_games.csv')
GOALIE_GAMES = os.path.join(DATA, 'goalie_games.csv')

NHL = 'https://api-web.nhle.com/v1'
HEADERS = {'User-Agent': 'nhl-model-personal/1.0 (non-commercial)'}
SHOT_TYPES = ('goal', 'shot-on-goal', 'missed-shot')
# Relocated franchises keep one name so their rolling form carries over
TEAM_FIX = {'PHX': 'UTA', 'ARI': 'UTA', 'ATL': 'WPG'}

_session = requests.Session()
_session.headers.update(HEADERS)


def get(url, tries=4):
    for i in range(tries):
        try:
            r = _session.get(url, timeout=30)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def _secs(t):
    m, s = t.split(':')
    return int(m) * 60 + int(s)


# ------------------------------------------------------------------ parsing
def parse_game(d):
    """One finished game's JSON -> (game dict, list of shot dicts, {playerId: name})."""
    home, away = d['homeTeam'], d['awayTeam']
    abbr = {home['id']: TEAM_FIX.get(home['abbrev'], home['abbrev']),
            away['id']: TEAM_FIX.get(away['abbrev'], away['abbrev'])}
    names = {p['playerId']: f"{p['firstName']['default']} {p['lastName']['default']}"
             for p in d.get('rosterSpots', [])}
    game = {'gameId': d['id'], 'season': int(str(d['season'])[:4]), 'gameType': d['gameType'],
            'gameDate': int(d['gameDate'].replace('-', '')),
            'home': abbr[home['id']], 'away': abbr[away['id']],
            'home_final': home.get('score'), 'away_final': away.get('score'),
            'result_type': (d.get('gameOutcome') or {}).get('lastPeriodType')}

    plays = sorted(d.get('plays', []), key=lambda p: p.get('sortOrder', 0))
    shots, prev = [], None
    for p in plays:
        per = p.get('periodDescriptor', {})
        det = p.get('details', {}) or {}
        t = (per.get('number', 1) - 1) * 1200 + _secs(p.get('timeInPeriod', '00:00'))
        if p['typeDescKey'] in SHOT_TYPES and per.get('periodType') != 'SO' and 'xCoord' in det:
            team_id = det.get('eventOwnerTeamId')
            sc = p.get('situationCode') or '1551'
            away_g, away_s, home_s, home_g = (int(c) for c in sc) if len(sc) == 4 else (1, 5, 5, 1)
            is_home = team_id == home['id']
            shots.append({
                'gameId': d['id'], 'period': per.get('number'), 't': t,
                'team': abbr.get(team_id), 'is_home': int(is_home),
                'x': det['xCoord'], 'y': det.get('yCoord', 0), 'zone': det.get('zoneCode'),
                'defending_side': p.get('homeTeamDefendingSide'),
                'shotType': det.get('shotType', 'unknown'), 'goal': int(p['typeDescKey'] == 'goal'),
                'on_goal': int(p['typeDescKey'] in ('goal', 'shot-on-goal')),
                'goalie': det.get('goalieInNetId'),
                'own_skaters': home_s if is_home else away_s,
                'opp_skaters': away_s if is_home else home_s,
                'empty_net': int((away_g if is_home else home_g) == 0),
                'prev_type': prev['typeDescKey'] if prev else 'none',
                'prev_same_team': int(bool(prev) and (prev.get('details') or {}).get('eventOwnerTeamId') == team_id),
                'prev_dt': t - prev['_t'] if prev else 999,
                'prev_x': (prev.get('details') or {}).get('xCoord', np.nan) if prev else np.nan,
                'prev_y': (prev.get('details') or {}).get('yCoord', np.nan) if prev else np.nan,
            })
        if p['typeDescKey'] not in ('stoppage', 'period-start', 'period-end', 'game-end', 'delayed-penalty'):
            prev = dict(p, _t=t)
        elif p['typeDescKey'] != 'delayed-penalty':
            prev = None   # a whistle resets rebound/rush context
    return game, shots, names


def fetch_game(game_id):
    d = get(f'{NHL}/gamecenter/{game_id}/play-by-play')
    if d is None or d.get('gameState') not in ('OFF', 'FINAL') or d.get('gameType') not in (2, 3):
        return None
    return parse_game(d)


# ------------------------------------------------------------------ shot geometry
def add_geometry(s):
    """Distance and angle to the net being attacked (nets sit at x = +/-89)."""
    s = s.copy()
    # Which end is attacked: use the API's defending side when given, otherwise infer it
    # from where that team's offensive-zone shots were in that period.
    side = np.where(s['defending_side'].isna(), np.nan,
                    np.where((s['defending_side'] == 'left') == (s['is_home'] == 1), 1.0, -1.0))
    oz = s[s['zone'] == 'O']
    med = oz.groupby(['gameId', 'period', 'team'])['x'].median().apply(np.sign).rename('oz_sign')
    s = s.join(med, on=['gameId', 'period', 'team'])
    s['dir'] = pd.Series(side, index=s.index).fillna(s['oz_sign']).fillna(np.sign(s['x']).replace(0, 1))
    gx = 89 * s['dir']
    s['dist'] = np.hypot(gx - s['x'], s['y'])
    s['angle'] = np.degrees(np.arctan2(np.abs(s['y']), np.abs(gx - s['x'])))
    s['behind_net'] = (np.abs(s['x']) > 89).astype(int) & (np.sign(s['x']) == s['dir']).astype(int)
    # Distance the puck moved since the previous event (rebounds / rush plays)
    s['prev_dist'] = np.hypot(s['x'] - s['prev_x'], s['y'] - s['prev_y']).fillna(100)
    return s.drop(columns=['oz_sign'])


# ------------------------------------------------------------------ aggregation
def aggregate(games, shots, names):
    """Shots with xG -> one row per team per game, and one row per goalie per game."""
    g = games.set_index('gameId')
    s = shots.copy()
    s['opp'] = np.where(s['is_home'] == 1, s['gameId'].map(g['away']), s['gameId'].map(g['home']))

    agg = s.groupby(['gameId', 'team']).agg(goalsFor=('goal', 'sum'), xGoalsFor=('xg', 'sum'),
                                             shotsOnGoalFor=('on_goal', 'sum')).reset_index()
    rows = []
    for gid, r in g.iterrows():
        for team, opp, ha in [(r['home'], r['away'], 'HOME'), (r['away'], r['home'], 'AWAY')]:
            rows.append({'gameId': gid, 'season': r['season'], 'gameType': r['gameType'],
                         'gameDate': r['gameDate'], 'playerTeam': team, 'opposingTeam': opp,
                         'home_or_away': ha, 'result_type': r['result_type'],
                         'won': int((r['home_final'] > r['away_final']) == (ha == 'HOME'))})
    t = pd.DataFrame(rows)
    t = t.merge(agg.rename(columns={'team': 'playerTeam'}), on=['gameId', 'playerTeam'], how='left')
    opp = agg.rename(columns={'team': 'opposingTeam', 'goalsFor': 'goalsAgainst',
                              'xGoalsFor': 'xGoalsAgainst', 'shotsOnGoalFor': 'shotsOnGoalAgainst'})
    t = t.merge(opp, on=['gameId', 'opposingTeam'], how='left')
    for c in ['goalsFor', 'goalsAgainst', 'xGoalsFor', 'xGoalsAgainst', 'shotsOnGoalFor', 'shotsOnGoalAgainst']:
        t[c] = t[c].fillna(0)

    # Goalies: shots faced with a goalie in net (empty-net shots excluded)
    faced = s[s['goalie'].notna() & (s['empty_net'] == 0)].copy()
    faced['goalie'] = faced['goalie'].astype(int)
    first_t = faced.groupby(['gameId', 'opp'])['t'].transform('min')
    faced['first'] = (faced['t'] == first_t).astype(int)
    gg = faced.groupby(['gameId', 'opp', 'goalie']).agg(
        xGoals=('xg', 'sum'), goals=('goal', 'sum'), ongoal=('on_goal', 'sum'),
        attempts=('xg', 'size'), started=('first', 'max')).reset_index()
    gg = gg.rename(columns={'opp': 'playerTeam', 'goalie': 'playerId'})
    gg['name'] = gg['playerId'].map(names)
    gg['gameDate'] = gg['gameId'].map(g['gameDate'])
    gg['season'] = gg['gameId'].map(g['season'])
    # Exactly one starter per team per game: the goalie who faced the first shot
    gg = gg.sort_values(['started', 'attempts'], ascending=False)
    gg['started'] = (~gg.duplicated(['gameId', 'playerTeam'])).astype(int)
    return t.sort_values(['gameDate', 'gameId']), gg.sort_values(['gameDate', 'gameId'])


# ------------------------------------------------------------------ download jobs
def _download(ids, workers=6):
    games, shots, names = [], [], {}
    with ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(fetch_game, ids)):
            if res:
                g, s, n = res
                games.append(g); shots.extend(s); names.update(n)
            if i and i % 500 == 0:
                print(f'  {i}/{len(ids)} game ids checked', flush=True)
    return pd.DataFrame(games), pd.DataFrame(shots), names


def season_ids(season):
    # Regular season ids run 0001-1312; playoff ids are sparse, so take them from the schedule later
    return [int(f'{season}02{n:04d}') for n in range(1, 1313)]


def backfill(first, last):
    os.makedirs(RAW, exist_ok=True)
    for season in range(first, last + 1):
        path = os.path.join(RAW, f'shots_{season}.csv.gz')
        if os.path.exists(path) and season != last:
            continue
        t0 = time.time()
        games, shots, names = _download(season_ids(season))
        shots.to_csv(path, index=False)
        games.to_csv(os.path.join(RAW, f'games_{season}.csv'), index=False)
        with open(os.path.join(RAW, f'names_{season}.json'), 'w') as f:
            json.dump({str(k): v for k, v in names.items()}, f)
        print(f'{season}: {len(games)} games, {len(shots)} shots ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'backfill':
        backfill(int(sys.argv[2]), int(sys.argv[3]))
    else:
        print(__doc__)
