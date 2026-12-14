# Write your code here :-)
import pandas as pd
goalies = pd.concat([
    pd.read_csv('2008_to_2024.csv'),
    pd.read_csv('2025.csv'),
    pd.read_csv('2026.csv'),
])
# --- Step 1: filter the goalie data and rate each goalie ---

# See which situation labels exist (we want the all-situations rows)
print(goalies['situation'].unique())

# Keep only all-situations rows, so each goalie has one row per game
g = goalies[goalies['situation'] == 'all'].copy()

# Keep regular season games only (game IDs with '02' in positions 5-6)
g = g[g['gameId'].astype(str).str[4:6] == '02']

# Goals saved above expected: positive means better than an average goalie
g['gsax'] = g['xGoals'] - g['goals']

# Sort each goalie's games in date order, so rolling math runs in order
g = g.sort_values(['playerId', 'gameDate'])
grp = g.groupby('playerId')

# Sum each goalie's GSAx and shots faced over their previous 30 games
# (shift(1) excludes the current game so the model can't peek at it)
g['gsax_sum'] = grp['gsax'].transform(
    lambda s: s.shift(1).rolling(30, min_periods=1).sum())
g['shots_sum'] = grp['ongoal'].transform(
    lambda s: s.shift(1).rolling(30, min_periods=1).sum())

# GSAx per shot, with 500 phantom average shots added so goalies with
# few games get pulled toward zero (league average)
g['goalie_gsax_rate'] = g['gsax_sum'].fillna(0) / (g['shots_sum'].fillna(0) + 500)


# --- Step 2: keep only the starter for each team in each game ---

# The goalie with the most ice time in a game is the starter
starters = (g.sort_values('icetime', ascending=False)
              .drop_duplicates(['gameId', 'playerTeam'])
              [['gameId', 'playerTeam', 'name', 'goalie_gsax_rate']])
print(starters.head())
print(len(starters))   # should be close to your team table's ~43,000 rows


# --- Step 3: sanity check the ratings against goalies you know ---

# Total GSAx per goalie for the 2025 season: best and worst
recent = g[g['season'] == 2025].groupby('name')['gsax'].sum().sort_values(ascending=False)
print(recent.head(10))   # top goalies of the season
print(recent.tail(5))    # worst performers

