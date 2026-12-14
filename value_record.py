# Write your code here :-)
import pandas as pd


def implied_prob(odds):
    # Break-even win probability for American odds
    if odds < 0:
        return -odds / (-odds + 100)
    return 100 / (odds + 100)


def payout(odds):
    # Profit on a winning $1 bet at these odds
    return 100 / -odds if odds < 0 else odds / 100


# Load the log and keep games with a result and both odds filled in
log = pd.read_csv('prediction_log.csv')
d = log.dropna(subset=['home_won', 'home_odds', 'away_odds']).copy()
d['home_won'] = d['home_won'].astype(int)
print(f'{len(d)} games with a result and odds')

# Build one row for each possible bet: the home side and the away side of every game
bets = []
for _, r in d.iterrows():
    for side in ['home', 'away']:
        prob = r['home_win_prob'] if side == 'home' else r['away_win_prob']
        odds = r[f'{side}_odds']
        won = (r['home_won'] == 1) if side == 'home' else (r['home_won'] == 0)
        bets.append({
            'team': r[side],
            'prob': prob,
            'edge': prob - implied_prob(odds),          # your probability minus break-even
            'profit': payout(odds) if won else -1,      # flat 1-unit stake
        })
bets = pd.DataFrame(bets)


def summarize(label, picks):
    # Print bets, wins, total profit, and return per unit staked
    if len(picks) == 0:
        print(f'{label}: no bets')
        return
    n = len(picks)
    wins = int((picks['profit'] > 0).sum())
    total = picks['profit'].sum()
    print(f'{label}: {n} bets, {wins} wins, profit {total:+.2f} units, ROI {total / n:+.1%}')


# Strategy 1: bet every side the model gives over 50% (always back the projected winner)
summarize('Bet projected winners', bets[bets['prob'] > 0.5])

# Strategy 2: bet only sides where your probability beats break-even by a minimum gap
for min_edge in [0.0, 0.03, 0.05]:
    summarize(f'Value bets, edge >= {min_edge:.0%}', bets[bets['edge'] >= min_edge])

print('Under about 300 bets, these results are mostly luck.')
