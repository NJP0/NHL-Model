"""Walk-forward backtest: for each test season, train only on earlier seasons.

    python -m nhl.backtest

Scores each configuration on home-win probability for games decided in
regulation or OT (shootouts left out, to match the earlier MoneyPuck-based numbers).
Lower log loss is better; a coin flip scores 0.693.
"""
import numpy as np
import pandas as pd
from scipy.stats import poisson

from . import features as F
from . import model as M
from . import store

TEST_SEASONS = [2022, 2023, 2024, 2025, 2026]


def home_win_prob(hxg, axg, ot_home=0.5):
    g = np.arange(M.MAX_GOALS + 1)
    ph = poisson.pmf(g[None, :], np.asarray(hxg)[:, None])
    pa = poisson.pmf(g[None, :], np.asarray(axg)[:, None])
    grid = ph[:, :, None] * pa[:, None, :]
    hb = g[:, None] > g[None, :]
    hw = (grid * hb).sum((1, 2))
    tie = (grid * (g[:, None] == g[None, :])).sum((1, 2))
    return hw + tie * ot_home


def evaluate(m, cfg, test_seasons=TEST_SEASONS, fixed_train_end=None, first_season=2010):
    out = []
    for s in test_seasons:
        end = fixed_train_end or s
        train = m[(m['season'] < end) & (m['season'] >= first_season)]
        test = m[m['season'] == s].copy()
        if test.empty:
            continue
        model = M.fit(train, cfg)
        test['xg'] = M.predict_xg(model, test, cfg)
        opp = test[['gameId', 'playerTeam', 'xg']].rename(columns={'playerTeam': 'opposingTeam', 'xg': 'opp_xg'})
        home = test[test['is_home'] == 1].merge(opp, on=['gameId', 'opposingTeam'])
        home = home[home['result_type'] != 'SO']
        p = np.clip(home_win_prob(home['xg'], home['opp_xg']), 1e-6, 1 - 1e-6)
        y = home['won'].astype(int).values
        out.append({'season': s, 'games': len(y),
                    'log_loss': -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)),
                    'accuracy': np.mean((p > 0.5) == y),
                    'goal_mae': (test['goalsFor'] - test['xg']).abs().mean()})
    return pd.DataFrame(out)


def run(configs):
    teams, goalies = store.load()
    # Check every config's stats exist before the slow part, so a stale column name
    # fails right away with a clear message instead of partway through the run
    for name, (cfg, _) in configs.items():
        missing = [s for s in cfg.stats if s not in teams.columns]
        if missing:
            raise KeyError(f"config {name!r} uses columns not in {store.pbp.TEAM_GAMES}: {missing}. "
                           f"Available: {', '.join(teams.columns)}")
    results = {}
    for name, (cfg, kw) in configs.items():
        t = F.team_table(teams, goalies, cfg)
        m = F.matchup_table(t, cfg)
        r = evaluate(m, cfg, **kw)
        results[name] = r
        w = r['games']
        print(f"{name:32s} log loss {np.average(r['log_loss'], weights=w):.4f}  "
              f"accuracy {np.average(r['accuracy'], weights=w):.3f}  "
              f"by season {' '.join(f'{x:.4f}' for x in r['log_loss'])}")
    return results


if __name__ == '__main__':
    C = F.Config
    run({
        'original (10-game, train<2023)': (C(form='rolling', window=10, goalie_window=30), {'fixed_train_end': 2023}),
        'original, retrained yearly':     (C(form='rolling', window=10, goalie_window=30), {}),
        'rolling 20':                     (C(form='rolling', window=20), {}),
        'ewm halflife 8':                 (C(halflife=8), {}),
        'ewm halflife 12':                (C(halflife=12), {}),
        'ewm halflife 20':                (C(halflife=20), {}),
        'ewm 16 + log features':          (C(log_features=True), {}),
        'ewm 16 + goalie 30g':            (C(goalie_window=30), {}),
        'current model (v3)':             (C(), {}),
    })
