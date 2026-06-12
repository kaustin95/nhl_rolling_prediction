"""
Backfill Odds Script
Re-processes all saved daily nhl_pregame_odds_*.json files using the corrected
parse_bookmaker_odds logic (name-matching, skip 3-way markets), then rebuilds
master_pregame_odds.json and re-applies odds to all matchwinner CSVs.

Run once to fix historical data after the pull_odds_api.py bug fix.
"""

import json
import glob
import pandas as pd
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / 'data' / 'forward_prediction'
MASTER_ODDS_JSON_PATH = DATA_DIR / 'master_pregame_odds.json'
MASTER_CSV_PATH = DATA_DIR / 'master_nhl_pregame_matchwinner.csv'

ODDS_COLUMNS = [
    'h2h_home_decimal_avg', 'h2h_away_decimal_avg',
    'home_odds_prob_avg', 'away_odds_prob_avg', 'h2h_bookmaker_count',
    'spread_home_decimal_avg', 'spread_away_decimal_avg',
    'spread_point', 'spread_bookmaker_count',
    'total_over_decimal_avg', 'total_under_decimal_avg',
    'total_point', 'total_bookmaker_count'
]


def american_to_decimal(american_odds):
    if american_odds >= 0:
        return (american_odds / 100) + 1
    else:
        return (100 / abs(american_odds)) + 1


def parse_bookmaker_odds(bookmakers, home_team, away_team):
    """Re-processes raw bookmaker data using name-matching, skipping 3-way markets."""

    h2h_odds = {'home': [], 'away': []}
    spread_odds = {'home': [], 'away': [], 'points': []}
    total_odds = {}

    for bookmaker in bookmakers:
        for market in bookmaker.get('markets', []):

            if market['key'] == 'h2h':
                outcomes = market['outcomes']

                # Skip 3-way markets (home/draw/away) - incompatible with 2-outcome model
                if len(outcomes) != 2:
                    continue

                home_outcome = next((o for o in outcomes if o['name'] == home_team), None)
                away_outcome = next((o for o in outcomes if o['name'] == away_team), None)

                if home_outcome and away_outcome:
                    h2h_odds['home'].append(home_outcome['price'])
                    h2h_odds['away'].append(away_outcome['price'])

            elif market['key'] == 'spreads':
                outcomes = market['outcomes']

                home_outcome = next((o for o in outcomes if o['name'] == home_team), None)
                away_outcome = next((o for o in outcomes if o['name'] == away_team), None)

                if home_outcome and away_outcome:
                    spread_odds['home'].append(home_outcome['price'])
                    spread_odds['away'].append(away_outcome['price'])
                    spread_odds['points'].append(home_outcome.get('point'))

            elif market['key'] == 'totals':
                outcomes = market['outcomes']
                for outcome in outcomes:
                    point = outcome.get('point')
                    if point is not None:
                        if point not in total_odds:
                            total_odds[point] = {'over': [], 'under': []}
                        if outcome['name'] == 'Over':
                            total_odds[point]['over'].append(outcome['price'])
                        elif outcome['name'] == 'Under':
                            total_odds[point]['under'].append(outcome['price'])

    result = {}

    if h2h_odds['home']:
        home_decimal = [american_to_decimal(o) for o in h2h_odds['home']]
        away_decimal = [american_to_decimal(o) for o in h2h_odds['away']]
        result['h2h_home_decimal_avg'] = sum(home_decimal) / len(home_decimal)
        result['h2h_away_decimal_avg'] = sum(away_decimal) / len(away_decimal)
        result['home_odds_prob_avg'] = 1 / result['h2h_home_decimal_avg']
        result['away_odds_prob_avg'] = 1 / result['h2h_away_decimal_avg']
        result['h2h_bookmaker_count'] = len(h2h_odds['home'])

    if spread_odds['home']:
        point_counts = Counter(spread_odds['points'])
        most_common_point = point_counts.most_common(1)[0][0]
        filtered_home, filtered_away = [], []
        for h, a, p in zip(spread_odds['home'], spread_odds['away'], spread_odds['points']):
            if p == most_common_point:
                filtered_home.append(h)
                filtered_away.append(a)
        if filtered_home:
            home_decimal = [american_to_decimal(o) for o in filtered_home]
            away_decimal = [american_to_decimal(o) for o in filtered_away]
            result['spread_home_decimal_avg'] = sum(home_decimal) / len(home_decimal)
            result['spread_away_decimal_avg'] = sum(away_decimal) / len(away_decimal)
            result['spread_point'] = most_common_point
            result['spread_bookmaker_count'] = len(filtered_home)

    if total_odds:
        point_counts = {p: len(d['over']) for p, d in total_odds.items()}
        most_common_total = max(point_counts, key=point_counts.get)
        over_odds = total_odds[most_common_total]['over']
        under_odds = total_odds[most_common_total]['under']
        if over_odds and under_odds:
            over_decimal = [american_to_decimal(o) for o in over_odds]
            under_decimal = [american_to_decimal(o) for o in under_odds]
            result['total_over_decimal_avg'] = sum(over_decimal) / len(over_decimal)
            result['total_under_decimal_avg'] = sum(under_decimal) / len(under_decimal)
            result['total_point'] = most_common_total
            result['total_bookmaker_count'] = len(over_odds)

    return result


def apply_odds_to_csv(csv_path, odds_by_teams):
    """Apply corrected odds to a matchwinner CSV. Clears old odds columns first."""
    if not csv_path.exists():
        return 0

    df = pd.read_csv(csv_path)

    # Clear existing odds columns so stale values don't persist
    for col in ODDS_COLUMNS:
        df[col] = None

    matches = 0
    for idx, row in df.iterrows():
        if 'start_date_utc' not in row or pd.isna(row['start_date_utc']):
            continue
        match_key = f"{row['home_abbrev']}_{row['away_abbrev']}_{str(row['start_date_utc'])}"
        if match_key in odds_by_teams:
            for col, value in odds_by_teams[match_key].items():
                df.at[idx, col] = value
            matches += 1

    df.to_csv(csv_path, index=False)
    return matches


def backfill():
    # --- Step 2: Re-process all daily odds JSON files ---
    daily_files = sorted(DATA_DIR.glob('nhl_pregame_odds_*.json'))
    print(f"Found {len(daily_files)} daily odds files to reprocess")

    all_corrected_odds = {}   # game_id -> corrected game dict (for master JSON)
    all_odds_by_teams = {}    # match_key -> averaged_odds (for CSV matching)

    for f in daily_files:
        print(f"\nReprocessing {f.name}...")
        with open(f) as fh:
            data = json.load(fh)

        corrected = {}
        for game_id, game in data.items():
            home_team = game['home_team']
            away_team = game['away_team']

            new_averaged_odds = parse_bookmaker_odds(
                game.get('bookmakers', []), home_team, away_team
            )

            old_count = game['averaged_odds'].get('h2h_bookmaker_count', 0)
            new_count = new_averaged_odds.get('h2h_bookmaker_count', 0)

            corrected_game = dict(game)
            corrected_game['averaged_odds'] = new_averaged_odds
            corrected[game_id] = corrected_game

            match_key = f"{game['home_abbrev']}_{game['away_abbrev']}_{game['commence_time'][:10]}"
            all_odds_by_teams[match_key] = new_averaged_odds

            print(f"  {home_team} vs {away_team}: h2h bookmakers {old_count} -> {new_count}")

        # Overwrite daily file with corrected averaged_odds
        with open(f, 'w') as fh:
            json.dump(corrected, fh, indent=2)

        all_corrected_odds.update(corrected)

    # --- Step 3: Rebuild master_pregame_odds.json ---
    print(f"\nRebuilding {MASTER_ODDS_JSON_PATH.name}...")
    master_odds = {}
    if MASTER_ODDS_JSON_PATH.exists():
        with open(MASTER_ODDS_JSON_PATH) as fh:
            master_odds = json.load(fh)

    master_odds.update(all_corrected_odds)

    with open(MASTER_ODDS_JSON_PATH, 'w') as fh:
        json.dump(master_odds, fh, indent=2)
    print(f"  Saved {len(master_odds)} records")

    # --- Step 4: Re-apply to master CSV ---
    print(f"\nUpdating {MASTER_CSV_PATH.name}...")
    matches = apply_odds_to_csv(MASTER_CSV_PATH, all_odds_by_teams)
    print(f"  Matched {matches} rows with corrected odds")

    # --- Step 5: Re-apply to all daily matchwinner CSVs ---
    daily_csvs = sorted(DATA_DIR.glob('nhl_pregame_matchwinner_*.csv'))
    print(f"\nUpdating {len(daily_csvs)} daily matchwinner CSVs...")
    for csv_path in daily_csvs:
        matches = apply_odds_to_csv(csv_path, all_odds_by_teams)
        print(f"  {csv_path.name}: {matches} rows matched")

    print("\nBackfill complete.")


if __name__ == "__main__":
    backfill()
