"""Poisson goals model and the score-grid math built on it."""
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import features as F

MAX_GOALS = 12


def fit(m, cfg, alpha=1e-4):
    X = F.transform(m[F.feature_names(cfg)], cfg)
    # Scaling the inputs first makes the fit converge in about a second
    model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=alpha, max_iter=1000))
    model.fit(X, m['goalsFor'])
    return model


def predict_xg(model, rows, cfg):
    return model.predict(F.transform(rows[F.feature_names(cfg)], cfg))


def score_grid(home_xg, away_xg):
    """Probability of every final regulation score, as a (home goals x away goals) matrix."""
    g = np.arange(MAX_GOALS + 1)
    return np.outer(poisson.pmf(g, home_xg), poisson.pmf(g, away_xg))


def game_probs(home_xg, away_xg, ot_home=0.5, total_line=5.5):
    """Win, puck-line and total probabilities from the two expected-goal numbers.

    Games tied after regulation go to OT/shootout; the home team wins those
    `ot_home` of the time (the backtest estimates this from history).
    """
    grid = score_grid(home_xg, away_xg)
    h, a = np.indices(grid.shape)
    reg_home, reg_away, tie = grid[h > a].sum(), grid[a > h].sum(), grid[h == a].sum()
    total = h + a
    idx = np.unravel_index(grid.argmax(), grid.shape)
    return {
        'home_win': reg_home + tie * ot_home,
        'away_win': reg_away + tie * (1 - ot_home),
        'reg_tie': tie,
        # Puck line: -1.5 means win by 2+ (an OT win is always by exactly 1)
        'home_-1.5': grid[h - a >= 2].sum(),
        'away_-1.5': grid[a - h >= 2].sum(),
        'home_+1.5': 1 - grid[a - h >= 2].sum(),
        'away_+1.5': 1 - grid[h - a >= 2].sum(),
        # Total goals: an OT game adds one goal (shootouts count one too)
        'over': (grid * ((total + (h == a)) > total_line)).sum(),
        'total_line': total_line,
        'likely_score': [int(idx[0]), int(idx[1])],
    }


# ---------------------------------------------------------------- odds helpers
def to_american(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return round(-100 * p / (1 - p)) if p >= 0.5 else round(100 * (1 - p) / p)


def implied_prob(odds):
    odds = float(odds)
    return -odds / (-odds + 100) if odds < 0 else 100 / (odds + 100)


def payout(odds):
    odds = float(odds)
    return 100 / -odds if odds < 0 else odds / 100


def ev_per_dollar(prob, odds):
    return prob * payout(odds) - (1 - prob)


def no_vig(odds_a, odds_b):
    """Market's fair probability for side A once the bookmaker's margin is removed."""
    a, b = implied_prob(odds_a), implied_prob(odds_b)
    return a / (a + b)
