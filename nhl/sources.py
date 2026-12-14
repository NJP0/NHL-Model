"""Live data: NHL schedule, results, rosters and starting goalies (api-web.nhle.com)
and sportsbook odds (ESPN's public scoreboard, which carries DraftKings lines)."""
import re
import time
import unicodedata
from functools import lru_cache

import requests

NHL = 'https://api-web.nhle.com/v1'
ESPN = 'https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard'
ESPN_SUMMARY = 'https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/summary'
HEADERS = {'User-Agent': 'nhl-model-personal/1.0 (non-commercial)'}

# ESPN uses a few different abbreviations from the NHL
ESPN_FIX = {'SJ': 'SJS', 'TB': 'TBL', 'LA': 'LAK', 'NJ': 'NJD', 'UTAH': 'UTA'}


def _get(url, params=None, tries=3):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=30)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def games_on(date):
    """All NHL games on a date (YYYY-MM-DD), with state and score once played."""
    out = []
    for g in _get(f'{NHL}/score/{date}').get('games', []):
        out.append({
            'id': g['id'],
            'game_type': g['gameType'],      # 1 preseason, 2 regular season, 3 playoffs
            'start_utc': g['startTimeUTC'],
            'state': g['gameState'],         # FUT/PRE before, LIVE/CRIT during, FINAL/OFF after
            'home': g['homeTeam']['abbrev'],
            'away': g['awayTeam']['abbrev'],
            'home_score': g['homeTeam'].get('score'),
            'away_score': g['awayTeam'].get('score'),
            'last_period': (g.get('gameOutcome') or {}).get('lastPeriodType'),  # REG / OT / SO
        })
    return out


def starting_goalies(game_id):
    """{team_abbrev: playerId} of the goalies who started a finished game."""
    box = _get(f'{NHL}/gamecenter/{game_id}/boxscore')
    out = {}
    for side in ['homeTeam', 'awayTeam']:
        team = box[side]['abbrev']
        for gk in box.get('playerByGameStats', {}).get(side, {}).get('goalies', []):
            if gk.get('starter'):
                out[team] = gk['playerId']
    return out


def roster_goalies(team):
    """[(playerId, 'First Last'), ...] for a team's current roster."""
    d = _get(f'{NHL}/roster/{team}/current')
    return [(g['id'], f"{g['firstName']['default']} {g['lastName']['default']}") for g in d.get('goalies', [])]


def _num(x):
    try:
        return float(str(x).replace('+', '')) if x not in (None, '', 'OFF', 'EVEN') else (100.0 if x == 'EVEN' else None)
    except ValueError:
        return None


def _line(o, which='close'):
    """One ESPN odds block -> our line dict. `which` is 'close' (latest line, or the closing line
    once the game has started) or 'open'; falls back to the other when one is missing."""
    ml, sp, tot = o.get('moneyline', {}), o.get('pointSpread', {}), o.get('total', {})
    other = 'open' if which == 'close' else 'close'
    cur = lambda side: (side or {}).get(which) or (side or {}).get(other) or {}
    return {
        'book': (o.get('provider') or {}).get('name', 'DraftKings'),
        'home_ml': _num(cur(ml.get('home')).get('odds')),
        'away_ml': _num(cur(ml.get('away')).get('odds')),
        'home_spread': _num(cur(sp.get('home')).get('line')),
        'home_spread_odds': _num(cur(sp.get('home')).get('odds')),
        'away_spread': _num(cur(sp.get('away')).get('line')),
        'away_spread_odds': _num(cur(sp.get('away')).get('odds')),
        'total': _num(str(cur(tot.get('over')).get('line', '')).lstrip('ou')) or o.get('overUnder'),
        'over_odds': _num(cur(tot.get('over')).get('odds')),
        'under_odds': _num(cur(tot.get('under')).get('odds')),
    }


def _teams(c):
    return {x['homeAway']: ESPN_FIX.get(x['team']['abbreviation'], x['team']['abbreviation'])
            for x in c['competitors']}
@lru_cache(maxsize=8)
def _espn_scoreboard(date):
    return _get(ESPN, params={'dates': date.replace('-', '')})


def name_key(name):
    """'Leevi Meriläinen' -> 'leevimerilainen', for matching names across sources."""
    s = unicodedata.normalize('NFKD', name or '').encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z]', '', s.lower())


def espn_goalies(date):
    """{(home, away): {team: {'name': ..., 'status': 'confirmed' | 'expected'}}} of ESPN's
    announced starting goalies for a date (YYYY-MM-DD).

    ESPN lists a probable starter for each team ahead of time ('Expected') and switches it
    to 'Confirmed' once the team or beat reporters announce the starter, usually after the
    morning skate and always by warmups."""
    out = {}
    for ev in _espn_scoreboard(date).get('events', []):
        c = ev['competitions'][0]
        teams, goalies = {}, {}
        for x in c['competitors']:
            abbr = ESPN_FIX.get(x['team']['abbreviation'], x['team']['abbreviation'])
            teams[x['homeAway']] = abbr
            for p in x.get('probables') or []:
                name = (p.get('athlete') or {}).get('fullName')
                status = ((p.get('status') or {}).get('type') or (p.get('status') or {}).get('name') or '').lower()
                if p.get('name') == 'probableStartingGoalie' and name and status in ('confirmed', 'expected'):
                    goalies[abbr] = {'name': name, 'status': status}
        if 'home' in teams and 'away' in teams:
            out[(teams['home'], teams['away'])] = goalies
    return out


def espn_odds(date):
    """{(home, away): {...}} of DraftKings lines from ESPN for a date (YYYY-MM-DD)."""
    d = _espn_scoreboard(date)
    out = {}
    for ev in d.get('events', []):
        c = ev['competitions'][0]
        if not c.get('odds'):
            continue
        teams = _teams(c)
        # 'close' is the latest line (ESPN keeps updating it until puck drop)
        out[(teams['home'], teams['away'])] = _line(c['odds'][0])
    return out


def espn_closing_odds(date, matchups=None):
    """{(home, away): {...}} of DraftKings closing lines for finished games on a date.

    Once a game is over ESPN drops the odds from the scoreboard, but each game's summary
    page still carries the final pre-game line ('close'). `matchups` limits the lookups to
    those (home, away) pairs, one request per game.
    """
    d = _get(ESPN, params={'dates': date.replace('-', '')})
    out = {}
    for ev in d.get('events', []):
        c = ev['competitions'][0]
        teams = _teams(c)
        key = (teams['home'], teams['away'])
        if matchups is not None and key not in matchups:
            continue
        if not (c.get('status', {}).get('type', {}).get('completed')):
            continue
        summary = _get(ESPN_SUMMARY, params={'event': ev['id']})
        pick = [p for p in summary.get('pickcenter') or [] if p.get('moneyline')]
        if pick:
            out[key] = _line(pick[0], 'close')
    return out
