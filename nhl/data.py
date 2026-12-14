"""Download MoneyPuck data files (team game-by-game and goalie game-by-game).

Data from MoneyPuck.com: free for non-commercial use, credit MoneyPuck.com.
Files are cached in data/raw/ and only re-downloaded when older than `max_age_hours`.
"""
import io
import os
import time
import zipfile

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw')

TEAMS_URL = 'https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv'
GOALIE_ZIP_URL = 'https://peter-tanner.com/moneypuck/downloads/seasonPlayersSummary/goalies/{}.zip'

HEADERS = {'User-Agent': 'nhl-model-personal/1.0 (non-commercial)'}

# Old/dotted names -> current abbreviations. Arizona moved to Utah in 2024, so
# ARI is mapped to UTA to keep that franchise's rolling form continuous.
TEAM_FIX = {'L.A': 'LAK', 'N.J': 'NJD', 'S.J': 'SJS', 'T.B': 'TBL', 'ARI': 'UTA'}


def _fresh(path, max_age_hours):
    return os.path.exists(path) and (time.time() - os.path.getmtime(path)) < max_age_hours * 3600


def _download(url, path):
    r = requests.get(url, headers=HEADERS, timeout=300)
    r.raise_for_status()
    if url.endswith('.zip'):
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            name = [n for n in z.namelist() if n.endswith('.csv')][0]
            with z.open(name) as src, open(path, 'wb') as dst:
                dst.write(src.read())
    else:
        with open(path, 'wb') as f:
            f.write(r.content)


def current_season(today=None):
    """MoneyPuck labels a season by the year it starts (2026 = 2026-27)."""
    today = today or pd.Timestamp.today()
    return today.year if today.month >= 8 else today.year - 1


def fetch_all(max_age_hours=6, today=None):
    """Make sure every file the model needs is on disk. Returns their paths."""
    os.makedirs(RAW, exist_ok=True)
    season = current_season(today)
    paths = {'teams': os.path.join(RAW, 'all_teams.csv'), 'goalies': []}

    if not _fresh(paths['teams'], max_age_hours):
        print('downloading all_teams.csv')
        _download(TEAMS_URL, paths['teams'])

    # 2008-2024 in one file, then one file per season after that
    chunks = ['2008_to_2024'] + [str(y) for y in range(2025, season + 1)]
    for chunk in chunks:
        p = os.path.join(RAW, f'goalies_{chunk}.csv')
        # Past seasons never change; only the current one needs refreshing
        stale = not os.path.exists(p) or (chunk == str(season) and not _fresh(p, max_age_hours))
        if stale:
            print(f'downloading goalies {chunk}')
            _download(GOALIE_ZIP_URL.format(chunk), p)
        paths['goalies'].append(p)
    return paths


TEAM_COLS = ['season', 'gameId', 'gameDate', 'playerTeam', 'opposingTeam', 'home_or_away',
             'situation', 'playoffGame', 'goalsFor', 'goalsAgainst', 'xGoalsFor', 'xGoalsAgainst',
             'scoreVenueAdjustedxGoalsFor', 'scoreVenueAdjustedxGoalsAgainst',
             'shotsOnGoalFor', 'shotsOnGoalAgainst', 'shotAttemptsFor', 'shotAttemptsAgainst']

GOALIE_COLS = ['playerId', 'name', 'gameId', 'season', 'playerTeam', 'opposingTeam', 'gameDate',
               'situation', 'icetime', 'xGoals', 'goals', 'ongoal']


def load_teams(path):
    df = pd.read_csv(path, usecols=TEAM_COLS)
    df = df[(df['situation'] == 'all') & (df['playoffGame'] == 0)].drop(columns=['situation', 'playoffGame'])
    for c in ['playerTeam', 'opposingTeam']:
        df[c] = df[c].replace(TEAM_FIX)
    return df.reset_index(drop=True)


def load_goalies(paths):
    g = pd.concat([pd.read_csv(p, usecols=GOALIE_COLS) for p in paths], ignore_index=True)
    g = g[(g['situation'] == 'all') & (g['gameId'].astype(str).str[4:6] == '02')].drop(columns='situation')
    for c in ['playerTeam', 'opposingTeam']:
        g[c] = g[c].replace(TEAM_FIX)
    return g.drop_duplicates(['playerId', 'gameId']).reset_index(drop=True)
