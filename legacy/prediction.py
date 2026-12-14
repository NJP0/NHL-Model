# Write your code here :-)
import pandas as pd

# Load the prediction log
log = pd.read_csv('prediction_log.csv')

# Keep only games where you've typed in a result (1 or 0) in home_won
done = log.dropna(subset=['home_won']).copy()
done['home_won'] = done['home_won'].astype(int)

# The model's pick is the side it gave more than 50% to
done['picked_home'] = done['home_win_prob'] > 0.5

# A pick is correct when the picked side matches who actually won
done['correct'] = done['picked_home'] == (done['home_won'] == 1)

# Win-loss record and accuracy
wins = int(done['correct'].sum())
total = len(done)
print(f'Record: {wins}-{total - wins} ({wins / total:.1%}) over {total} games')

# Baseline to compare against: how often the home team won
print(f'Home team won: {(done["home_won"] == 1).mean():.1%} of games')

# Calibration check: home wins the model expected vs home wins that happened
print(f'Expected home wins: {done["home_win_prob"].sum():.1f}')
print(f'Actual home wins:   {done["home_won"].sum()}')

# Your most recent 10 games, newest last
print(done[['date', 'home', 'away', 'home_win_prob', 'home_won', 'correct']].tail(10))
