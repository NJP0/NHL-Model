"""Our own expected-goals (xG) model, trained on NHL play-by-play shots.

    python -m nhl.xg train     # fit on 2010-2021 shots, report accuracy on 2022+, save models/xg.joblib

Each unblocked shot attempt (goal, shot on goal, miss) gets a goal probability from
its distance, angle, shot type, manpower, empty net, and what happened just before it
(rebounds and rush chances).

The NHL changed how it records shot locations in 2022-23 (more shots logged close to
the net, many more misses), so the model has a recording-era flag. It trains on all
seasons, the way public xG models such as MoneyPuck's do; accuracy is reported on a
random 20% of games it never saw.
"""
import glob
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score

from . import pbp

MODEL_PATH = os.path.join(pbp.ROOT, 'models', 'xg.joblib')
TRACKING_ERA = 2022     # first season of the newer shot-location recording
SHOT_TYPES = ['wrist', 'snap', 'slap', 'backhand', 'tip-in', 'deflected', 'wrap-around',
              'poke', 'bat', 'between-legs', 'cradle']
PREV_TYPES = ['faceoff', 'hit', 'giveaway', 'takeaway', 'blocked-shot', 'missed-shot',
              'shot-on-goal', 'goal', 'penalty', 'none']
FEATURES = ['dist', 'angle', 'shot_type', 'own_skaters', 'opp_skaters', 'empty_net',
            'prev_type', 'prev_same_team', 'prev_dt', 'prev_dist', 'behind_net', 'rebound', 'period3plus',
            'tracking_era']
CATEGORICAL = ['shot_type', 'prev_type']


def features(s):
    """Shot rows (after pbp.add_geometry) -> model input frame."""
    X = pd.DataFrame(index=s.index)
    X['dist'] = s['dist'].clip(0, 200)
    X['angle'] = s['angle']
    X['shot_type'] = pd.Categorical(s['shotType'].where(s['shotType'].isin(SHOT_TYPES), 'wrist'),
                                    categories=SHOT_TYPES).codes
    X['own_skaters'] = s['own_skaters'].clip(3, 6)
    X['opp_skaters'] = s['opp_skaters'].clip(3, 6)
    X['empty_net'] = s['empty_net']
    X['prev_type'] = pd.Categorical(s['prev_type'].where(s['prev_type'].isin(PREV_TYPES), 'none'),
                                    categories=PREV_TYPES).codes
    X['prev_same_team'] = s['prev_same_team']
    X['prev_dt'] = s['prev_dt'].clip(0, 120)
    X['prev_dist'] = s['prev_dist'].clip(0, 200)
    X['behind_net'] = s['behind_net']
    X['rebound'] = ((s['prev_type'].isin(['shot-on-goal', 'missed-shot', 'blocked-shot']))
                    & (s['prev_dt'] <= 3)).astype(int)
    X['period3plus'] = (s['period'] >= 3).astype(int)
    X['tracking_era'] = (s['season'] >= TRACKING_ERA).astype(int)
    return X[FEATURES]


def load_raw_shots(first=2010, last=None):
    out = []
    for path in sorted(glob.glob(os.path.join(pbp.RAW, 'shots_*.csv.gz'))):
        season = int(os.path.basename(path)[6:10])
        if season < first or (last and season > last):
            continue
        s = pd.read_csv(path)
        s['season'] = season
        out.append(s)
    return pbp.add_geometry(pd.concat(out, ignore_index=True))


def train():
    s = load_raw_shots()
    X, y = features(s), s['goal']
    # Hold out whole games (not single shots) for the accuracy check
    held = (s['gameId'] * 2654435761 % 100) < 20
    tr, te = ~held, held
    cat = [FEATURES.index(c) for c in CATEGORICAL]
    model = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           min_samples_leaf=200, l2_regularization=1.0,
                                           categorical_features=cat, early_stopping=True,
                                           validation_fraction=0.1, random_state=0)
    model.fit(X[tr], y[tr])
    p = model.predict_proba(X[te])[:, 1]
    base = np.full(te.sum(), y[tr].mean())
    print(f'shots: {tr.sum():,} train, {te.sum():,} test')
    print(f'test log loss {log_loss(y[te], p):.4f} (constant rate {log_loss(y[te], base):.4f}), AUC {roc_auc_score(y[te], p):.3f}')
    print(f'test goals {y[te].sum():,} vs xG {p.sum():,.0f}')
    by = pd.DataFrame({'season': s.loc[te, 'season'], 'g': y[te].values, 'xg': p}).groupby('season').sum()
    print(by.assign(ratio=by['g'] / by['xg']).round(3).to_string())
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    # Final model: refit on every shot
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)
    print(f'saved {MODEL_PATH}')
    return model


_model = None


def predict(s):
    """Goal probability for each shot row (rows must already have pbp.add_geometry applied)."""
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    if len(s) == 0:
        return np.array([])
    return _model.predict_proba(features(s))[:, 1]


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'train':
        train()
    else:
        print(__doc__)
