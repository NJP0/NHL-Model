"""The two tables the model trains on, kept in the repo:

    data/team_games.csv    one row per team per game: goals, xG, shots on goal, result
    data/goalie_games.csv  one row per goalie per game: xG faced, goals allowed, shots, started

    python -m nhl.store build    # rebuild both from the downloaded play-by-play (after nhl.pbp backfill)
    python -m nhl.store update   # add games finished since the last row (what the daily job runs)
"""
import glob
import json
import os
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from . import pbp, xg

ET = ZoneInfo('America/New_York')


def _scored(games, shots, names):
    shots = pbp.add_geometry(shots)
    shots['season'] = shots['gameId'].map(games.set_index('gameId')['season'])
    shots['xg'] = xg.predict(shots)
    return pbp.aggregate(games, shots, names)


def build():
    teams, goalies = [], []
    for path in sorted(glob.glob(os.path.join(pbp.RAW, 'games_*.csv'))):
        season = os.path.basename(path)[6:10]
        games = pd.read_csv(path)
        shots = pd.read_csv(os.path.join(pbp.RAW, f'shots_{season}.csv.gz'))
        with open(os.path.join(pbp.RAW, f'names_{season}.json')) as f:
            names = {int(k): v for k, v in json.load(f).items()}
        t, g = _scored(games, shots, names)
        teams.append(t); goalies.append(g)
        print(f'{season}: {len(games)} games')
    save(pd.concat(teams), pd.concat(goalies))


def save(teams, goalies):
    teams = teams.drop_duplicates(['gameId', 'playerTeam'], keep='last').sort_values(['gameDate', 'gameId', 'home_or_away'])
    goalies = goalies.drop_duplicates(['gameId', 'playerId'], keep='last').sort_values(['gameDate', 'gameId', 'playerTeam'])
    teams.round(4).to_csv(pbp.TEAM_GAMES, index=False)
    goalies.round(4).to_csv(pbp.GOALIE_GAMES, index=False)
    print(f'saved {len(teams)} team rows, {len(goalies)} goalie rows')


def load():
    return pd.read_csv(pbp.TEAM_GAMES), pd.read_csv(pbp.GOALIE_GAMES)


def update(through=None):
    """Download every game finished between the last stored date and `through` (default: yesterday, ET)."""
    teams, goalies = load()
    through = through or (datetime.now(ET).date() - timedelta(days=1)).isoformat()
    last = str(teams['gameDate'].max())
    start = datetime.strptime(last, '%Y%m%d').date()   # re-check the last day in case it was partial
    have = set(teams['gameId'])
    ids = []
    d = start
    while d.isoformat() <= through:
        day = pbp.get(f'{pbp.NHL}/score/{d.isoformat()}') or {}
        ids += [g['id'] for g in day.get('games', [])
                if g.get('gameType') in (2, 3) and g.get('gameState') in ('OFF', 'FINAL') and g['id'] not in have]
        d += timedelta(days=1)
    print(f'{len(ids)} new games from {start} to {through}')
    if not ids:
        return 0
    games, shots, names = pbp._download(ids)
    if games.empty:
        return 0
    t, g = _scored(games, shots, names)
    save(pd.concat([teams, t]), pd.concat([goalies, g]))
    return len(games)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'build':
        build()
    elif cmd == 'update':
        update(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        print(__doc__)
