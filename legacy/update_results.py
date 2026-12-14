# Write your code here :-)
import pandas as pd

# Old dotted team names -> the plain names used everywhere else
team_fix = {'L.A': 'LAK', 'N.J': 'NJD', 'S.J': 'SJS', 'T.B': 'TBL'}

# Load the team file, keeping one regular-season row per team per game
df = pd.read_csv('all_teams.csv')
df = df[(df['situation'] == 'all') & (df['playoffGame'] == 0)].copy()
df['playerTeam'] = df['playerTeam'].replace(team_fix)

# Load the prediction log
log = pd.read_csv('prediction_log.csv')

# Turn the log's dates (2026-10-14) into the data's format (20261014)
log_dates = pd.to_datetime(log['date']).dt.strftime('%Y%m%d').astype(int)

filled = 0
for i, row in log.iterrows():
    # Skip games that already have a result
    if pd.notna(row['home_won']):
        continue

    # Find the home team's row for that game in the data
    match = df[(df['gameDate'] == log_dates[i]) & (df['playerTeam'] == row['home'])]
    if len(match) == 0:
        continue   # game isn't in the data yet

    goals_for = match.iloc[0]['goalsFor']
    goals_against = match.iloc[0]['goalsAgainst']
    if goals_for == goals_against:
        continue   # tied in the data (likely a shootout), so fill this one in by hand

    # 1 if the home team scored more, 0 if the away team did
    log.at[i, 'home_won'] = int(goals_for > goals_against)
    filled += 1

# Save over the same file, keeping the results as whole numbers
log['home_won'] = log['home_won'].astype('Int64')
log.to_csv('prediction_log.csv', index=False)
print(f'Filled in {filled} results')
