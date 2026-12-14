"""Turn the team-game and goalie-game tables (built from NHL play-by-play) into model features.

Every feature for a game uses only games played *before* it (shift(1)), so the
backtest never peeks at the result it's predicting.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

STATS = ['xGoalsFor', 'xGoalsAgainst', 'goalsFor', 'goalsAgainst',
         'shotsOnGoalFor', 'shotsOnGoalAgainst']


@dataclass
class Config:
    stats: list = field(default_factory=lambda: list(STATS))
    form: str = 'ewm'          # 'rolling' (your original: plain 10-game mean) or 'ewm'
    window: int = 10           # games, for form='rolling'
    halflife: float = 16.0     # games, for form='ewm' (backtest-tuned)
    min_games: int = 5
    goalie_window: int = 60    # goalie games in the GSAx rating (backtest-tuned)
    goalie_shrink: float = 500  # phantom league-average shots added to every goalie
    log_features: bool = False  # use log of the team rates (multiplicative effects)


def _form(series, cfg, shift=True):
    s = series.shift(1) if shift else series
    if cfg.form == 'rolling':
        return s.rolling(cfg.window, min_periods=cfg.window).mean()
    return s.ewm(halflife=cfg.halflife, min_periods=cfg.min_games).mean()


# ---------------------------------------------------------------- goalies
def goalie_table(g, cfg):
    """Per goalie-game rating going *into* that game (GSAx per 100 shots, shrunk to 0)."""
    g = g.copy()
    g['gsax'] = g['xGoals'] - g['goals']
    g = g.sort_values(['playerId', 'gameDate'])
    grp = g.groupby('playerId')
    roll = lambda s: s.shift(1).rolling(cfg.goalie_window, min_periods=1).sum()
    g['gsax_sum'] = grp['gsax'].transform(roll).fillna(0)
    g['shots_sum'] = grp['ongoal'].transform(roll).fillna(0)
    g['goalie_rating'] = g['gsax_sum'] / (g['shots_sum'] + cfg.goalie_shrink) * 100
    return g


def starters(g):
    """Each team's starting goalie in each game (the one in net for the first shot)."""
    return (g[g['started'] == 1].drop_duplicates(['gameId', 'playerTeam'])
             [['gameId', 'playerTeam', 'playerId', 'name', 'gameDate', 'goalie_rating']])


def goalie_ratings_now(g, cfg):
    """Each goalie's current rating, using their most recent games (no shift: next game is unplayed)."""
    g = g.copy()
    g['gsax'] = g['xGoals'] - g['goals']
    recent = g.sort_values('gameDate').groupby('playerId').tail(cfg.goalie_window)
    out = recent.groupby('playerId').agg(name=('name', 'last'), team=('playerTeam', 'last'),
                                         gsax=('gsax', 'sum'), shots=('ongoal', 'sum'),
                                         last_game=('gameDate', 'max'))
    out['rating'] = out['gsax'] / (out['shots'] + cfg.goalie_shrink) * 100
    return out


# ---------------------------------------------------------------- teams
def team_table(teams, g, cfg):
    """One row per team per game with pre-game form, rest and goalie features."""
    t = teams.sort_values(['playerTeam', 'gameDate']).copy()
    t['date'] = pd.to_datetime(t['gameDate'].astype(str), format='%Y%m%d')
    grp = t.groupby('playerTeam')
    t['rest_days'] = grp['date'].diff().dt.days.clip(upper=7).fillna(7)
    t['b2b'] = (t['rest_days'] == 1).astype(int)
    for s in cfg.stats:
        t[f'{s}_form'] = grp[s].transform(lambda x: _form(x, cfg))

    st = starters(goalie_table(g, cfg))[['gameId', 'playerTeam', 'goalie_rating']]
    t = t.merge(st, on=['gameId', 'playerTeam'], how='left')
    t['goalie_rating'] = t['goalie_rating'].fillna(0)
    return t


def form_cols(cfg):
    return [f'{s}_form' for s in cfg.stats]


def feature_names(cfg):
    f = form_cols(cfg)
    return f + ['opp_' + c for c in f] + ['is_home', 'b2b', 'opp_b2b', 'goalie_rating', 'opp_goalie_rating']


def transform(X, cfg):
    if not cfg.log_features:
        return X
    X = X.copy()
    for c in X.columns:
        if c.endswith('_form'):
            X[c] = np.log(X[c].clip(lower=0.1))
    return X


def matchup_table(t, cfg):
    """Join each team row to its opponent's features; keep games with both sides present."""
    own = form_cols(cfg) + ['b2b', 'goalie_rating']
    opp = t[['gameId', 'playerTeam'] + own].rename(
        columns={c: 'opp_' + c for c in own} | {'playerTeam': 'opposingTeam'})
    m = t.merge(opp, on=['gameId', 'opposingTeam'])
    m['is_home'] = (m['home_or_away'] == 'HOME').astype(int)
    m = m.dropna(subset=feature_names(cfg))
    counts = m['gameId'].value_counts()
    return m[m['gameId'].isin(counts[counts == 2].index)].reset_index(drop=True)


def team_form_now(t, cfg):
    """Each team's form after its latest game, plus that game's date."""
    rows = {}
    for team, grp in t.groupby('playerTeam'):
        grp = grp.sort_values('gameDate')
        rows[team] = {f'{s}_form': _form(grp[s], cfg, shift=False).iloc[-1] for s in cfg.stats}
        rows[team]['last_game'] = grp['date'].iloc[-1]
    return pd.DataFrame.from_dict(rows, orient='index')
