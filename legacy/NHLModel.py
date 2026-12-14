# Write your code here :-)
import pandas as pd
import csv
import os
from datetime import date

# The log file sits next to this script, so Python always finds it
LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prediction_log.csv')

df = pd.read_csv('all_teams.csv',index_col = 0)

pd.set_option('display.max_columns', None)

cols = ['season','gameId','gameDate', 'playerTeam', 'opposingTeam',
        'home_or_away', 'goalsFor', 'goalsAgainst', 'xGoalsFor',
        'xGoalsAgainst', 'shotsOnGoalFor', 'shotsOnGoalAgainst']

games = df[(df['situation'] == 'all') & (df['playoffGame'] == 0)][cols]
games = games.reset_index()
team_fix = {'L.A': 'LAK', 'N.J': 'NJD', 'S.J': 'SJS', 'T.B': 'TBL'}

#print(games['gameDate'].max())

# Apply to every column that holds a team name
for col in ['team', 'playerTeam', 'opposingTeam']:
    games[col] = games[col].replace(team_fix)
games = games.sort_values(['playerTeam', 'gameDate'])
games['date'] = pd.to_datetime(games['gameDate'].astype(str), format='%Y%m%d')
games['rest_days'] = games.groupby('team')['date'].diff().dt.days
games['rest_days'] = games['rest_days'].clip(upper=7).fillna(7)
games['b2b'] = (games['rest_days'] == 1).astype(int)

# --- 3. Goalie setup: load the goalie files and build `starters` ---
# (paste goalie Steps 1 and 2 here; they must run before the merge below)
# --- Load the goalie files and stack them into one table ---
# (copy these three read_csv lines from your scratch file so the names match yours)
goalies = pd.concat([
    pd.read_csv('2008_to_2024.csv'),
    pd.read_csv('2025.csv'),
    pd.read_csv('2026.csv'),
])

# --- Rate each goalie using only their previous games ---

# Keep all-situations rows, so each goalie has one row per game
g = goalies[goalies['situation'] == 'all'].copy()

# Keep regular season games only
g = g[g['gameId'].astype(str).str[4:6] == '02']

# Goals saved above expected: positive means better than an average goalie
g['gsax'] = g['xGoals'] - g['goals']

# Put each goalie's games in date order
g = g.sort_values(['playerId', 'gameDate'])
grp = g.groupby('playerId')

#print(g['gameDate'].max())

# Sum GSAx and shots faced over the previous 30 games (shift(1) skips the current game)
g['gsax_sum'] = grp['gsax'].transform(
    lambda s: s.shift(1).rolling(30, min_periods=1).sum())
g['shots_sum'] = grp['ongoal'].transform(
    lambda s: s.shift(1).rolling(30, min_periods=1).sum())

# GSAx per shot, pulled toward zero for goalies with little history
g['goalie_gsax_rate'] = g['gsax_sum'].fillna(0) / (g['shots_sum'].fillna(0) + 500)

# --- Keep only each game's starter (the goalie with the most ice time) ---
starters = (g.sort_values('icetime', ascending=False)
              .drop_duplicates(['gameId', 'playerTeam'])
              [['gameId', 'playerTeam', 'name', 'goalie_gsax_rate']])


# --- 4. The block you pasted goes here ---

starters = starters.rename(columns={'playerTeam': 'team'})
games = games.merge(starters[['gameId', 'team', 'goalie_gsax_rate']],
                    on=['gameId', 'team'], how='left')
#print(games['goalie_gsax_rate'].isna().sum())
games['goalie_gsax_rate'] = games['goalie_gsax_rate'].fillna(0)

# Fill games with no starter data with league average
games['goalie_gsax_rate'] = games['goalie_gsax_rate'].fillna(0)

# Rescale to per-100-shots so training matches the live ratings from goalie_now
games['goalie_gsax_rate'] = games['goalie_gsax_rate'] * 100

# Take each goalie's most recent 30 games. There's no shift(1) here,
# because the game we're predicting hasn't happened yet.
recent_g = g.groupby('playerId').tail(30)

# Add up goals saved above expected and shots faced per goalie
goalie_now = recent_g.groupby('name').agg(
    gsax=('gsax', 'sum'), shots=('ongoal', 'sum'))

# Same formula and per-100-shots scale as the training data
goalie_now['rating'] = goalie_now['gsax'] / (goalie_now['shots'] + 500) * 100

# Each team's most recent starter, used if you don't name one
last_starter = (g.sort_values('icetime', ascending=False)
                 .drop_duplicates(['gameId', 'playerTeam'])
                 .sort_values('gameDate')
                 .groupby('playerTeam').tail(1)
                 .set_index('playerTeam')['name'])


def goalie_rating(name, team):
    # No goalie named: fall back to the team's last starter
    if name is None:
        name = last_starter[team]
        print(f'{team}: no goalie given, using last starter {name}')
    # Known goalie: return the current rating
    if name in goalie_now.index:
        return goalie_now.loc[name, 'rating']
    # Unknown name (typo or brand-new goalie): treat as league average
    print(f'warning: {name} not found, using league average')
    return 0

games['xGoalsFor_avg10'] = (
    games.groupby('playerTeam')['xGoalsFor']
    .transform(lambda s: s.shift(1).rolling(10).mean())
)

nyr = games[games['playerTeam'] == 'NYR'].head(13)
#print(nyr[['gameDate', 'xGoalsFor', 'xGoalsFor_avg10']])



stats = ['xGoalsFor', 'xGoalsAgainst', 'goalsFor', 'goalsAgainst',
         'shotsOnGoalFor', 'shotsOnGoalAgainst']

for stat in stats:
    games[f'{stat}_avg10'] = (
        games.groupby('playerTeam')[stat]
        .transform(lambda s: s.shift(1).rolling(10).mean())
    )

games = games.dropna()

avg_cols = [f'{s}_avg10' for s in stats]

opp = games[['gameId', 'team'] + avg_cols + ['b2b', 'goalie_gsax_rate']].copy()
opp = opp.rename(columns={c: 'opp_' + c for c in avg_cols + ['b2b', 'goalie_gsax_rate']})
opp = opp.rename(columns={'team': 'opposingTeam'})

model_df = games.merge(opp, on=['gameId', 'opposingTeam'])
#print(model_df.head())
#print(len(model_df))

counts = model_df['gameId'].value_counts()

bad_ids = counts[counts != 2].index
model_df = model_df[~model_df['gameId'].isin(bad_ids)]

from sklearn.linear_model import PoissonRegressor

model_df['is_home'] = (model_df['home_or_away'] == 'HOME').astype(int)

features = ([f'{s}_avg10' for s in stats]
            + [f'opp_{s}_avg10' for s in stats]
            + ['is_home', 'b2b', 'opp_b2b',
               'goalie_gsax_rate', 'opp_goalie_gsax_rate'])

train = model_df[model_df['season'] < 2023]
test = model_df[model_df['season'] >= 2023]

X_train, y_train = train[features], train['goalsFor']
X_test, y_test = test[features], test['goalsFor']

model = PoissonRegressor(alpha=0.0001, max_iter=1000)
model.fit(X_train, y_train)

pred = model.predict(X_test)
baseline = y_train.mean()

#print('baseline error:', (y_test - baseline).abs().mean())
#print('model error:   ', (y_test - pred).abs().mean())

test = test.copy()
test['pred_goals'] = pred

opp_pred = test[['gameId', 'team', 'pred_goals']].rename(
    columns={'team': 'opposingTeam', 'pred_goals': 'opp_pred_goals'})
test = test.merge(opp_pred, on=['gameId', 'opposingTeam'])

decided = test[test['goalsFor'] != test['goalsAgainst']]
won = decided['goalsFor'] > decided['goalsAgainst']

model_picks = decided['pred_goals'] > decided['opp_pred_goals']
home_picks = decided['is_home'] == 1

#print('model picks winner:', (model_picks == won).mean())
#print('home-team baseline:', (home_picks == won).mean())

from scipy.stats import poisson

def predict_game(home_xg, away_xg, max_goals=10):
    probs = {}
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            probs[(h, a)] = poisson.pmf(h, home_xg) * poisson.pmf(a, away_xg)

    best_score = max(probs, key=probs.get)
    home_win = sum(p for (h, a), p in probs.items() if h > a)
    away_win = sum(p for (h, a), p in probs.items() if a > h)
    tie = sum(p for (h, a), p in probs.items() if h == a)
    return best_score, home_win, away_win, tie

row = test[test['is_home'] == 1].iloc[0]
score, hw, aw, tie = predict_game(row['pred_goals'], row['opp_pred_goals'])
#print(f"{row['team']} vs {row['opposingTeam']}")
#print(f"most likely score: {score[0]}-{score[1]}")
#print(f"home win {hw:.1%}, away win {aw:.1%}, tied after 60 min {tie:.1%}")

import numpy as np

home_rows = test[test['is_home'] == 1].copy()

g = np.arange(11)
ph = poisson.pmf(g[None, :], home_rows['pred_goals'].values[:, None])
pa = poisson.pmf(g[None, :], home_rows['opp_pred_goals'].values[:, None])
grid = ph[:, :, None] * pa[:, None, :]

home_better = g[:, None] > g[None, :]
hw = (grid * home_better).sum(axis=(1, 2))
aw = (grid * home_better.T).sum(axis=(1, 2))
home_rows['p_home'] = hw / (hw + aw)

home_rows['home_won'] = home_rows['goalsFor'] > home_rows['goalsAgainst']
decided = home_rows[home_rows['goalsFor'] != home_rows['goalsAgainst']].copy()

decided['bucket'] = pd.cut(decided['p_home'], [0, .35, .45, .55, .65, 1])
#print(decided.groupby('bucket')['home_won'].agg(['mean', 'count']))

latest = (games.sort_values(['team', 'gameDate'])
          .groupby('team')
          .tail(10)
          .groupby('team')[stats]
          .mean())

#print(games['gameDate'].max())
#print(latest.loc['NYR'])
def to_american(p):
    if p >= 0.5:
        return round(-100 * p / (1 - p))
    return round(100 * (1 - p) / p)

def implied_prob(odds):
    # Break-even win probability for American odds (-150 -> 60%, +150 -> 40%)
    if odds < 0:
        return -odds / (-odds + 100)
    return 100 / (odds + 100)


def ev_per_dollar(prob, odds):
    # Profit on a winning $1 bet at these odds
    payout = 100 / -odds if odds < 0 else odds / 100
    # Expected profit per $1 staked, given your win probability
    return prob * payout - (1 - prob)

def log_prediction(game_date, home, away, home_goalie, away_goalie,
                   home_xg, away_xg, home_ml, away_ml,
                   home_odds=None, away_odds=None):
    # Check whether the log file exists yet
    new_file = not os.path.exists(LOG_FILE)

    # Skip the game if it's already in the log (so re-running doesn't add duplicates)
    if not new_file:
        with open(LOG_FILE) as f:
            for row in csv.DictReader(f):
                if (row['date'] == str(game_date) and row['home'] == home
                        and row['away'] == away):
                    return

    # Add one row at the bottom of the file
    with open(LOG_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        # Write the column names only when the file is first created
        if new_file:
            writer.writerow(['date', 'home', 'away', 'home_goalie', 'away_goalie',
                             'home_xg', 'away_xg', 'home_win_prob', 'away_win_prob',
                             'home_won', 'home_odds', 'away_odds'])
        # home_won stays blank until the result is filled in; odds are blank if not given
        writer.writerow([game_date, home, away, home_goalie or '', away_goalie or '',
                         round(home_xg, 2), round(away_xg, 2),
                         round(home_ml, 3), round(away_ml, 3), '',
                         '' if home_odds is None else home_odds,
                         '' if away_odds is None else away_odds])

def predict_matchup(home, away, home_goalie=None, away_goalie=None,
                    home_b2b=0, away_b2b=0, game_date=None, log=False,
                    home_odds=None, away_odds=None):
    # Current form for each team
    h = latest.loc[home]
    a = latest.loc[away]

    # Starting goalie ratings
    hg = goalie_rating(home_goalie, home)
    ag = goalie_rating(away_goalie, away)

    # One row per team: own stats, opponent stats, then is_home, b2b flags, goalie ratings
    home_row = [h[s] for s in stats] + [a[s] for s in stats] + [1, home_b2b, away_b2b, hg, ag]
    away_row = [a[s] for s in stats] + [h[s] for s in stats] + [0, away_b2b, home_b2b, ag, hg]

    X = pd.DataFrame([home_row, away_row], columns=features)
    home_xg, away_xg = model.predict(X)
    # ... the rest of your function is unchanged

    score, hw, aw, tie = predict_game(home_xg, away_xg)
    home_ml = hw + tie * 0.5
    away_ml = aw + tie * 0.5

    print(f'{away} at {home}')
    print(f'expected goals: {home} {home_xg:.2f}, {away} {away_xg:.2f}')
    print(f'full-game win prob: {home} {home_ml:.1%}, {away} {away_ml:.1%}')
    print(f'{home} fair line: {to_american(home_ml)}')
    print(f'{away} fair line: {to_american(away_ml)}')
    print()

      # If you entered odds, show how your probability compares with the price
    if home_odds is not None and away_odds is not None:
        for team, prob, odds in [(home, home_ml, home_odds), (away, away_ml, away_odds)]:
            print(f'{team}: model {prob:.1%}, break-even {implied_prob(odds):.1%}, '
                  f'EV per $1: {ev_per_dollar(prob, odds):+.3f}')

       # Save the prediction only when log=True (so test runs don't clutter the file)
    if log:
        log_prediction(game_date or date.today(), home, away, home_goalie, away_goalie,
                       home_xg, away_xg, home_ml, away_ml, home_odds, away_odds)


#print(games['gameDate'].max())


#print(goalie_now[goalie_now.index.str.contains('Ukko')])

predict_matchup('SEA', 'VAN', home_goalie='Philipp Grubauer', away_goalie='Leevi Merilainen',home_odds=-117 , away_odds=113, log=True)







