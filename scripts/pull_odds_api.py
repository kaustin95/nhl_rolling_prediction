"""
NHL Odds API Integration
Pulls betting odds from TheOddsAPI and merges with pregame predictions.
"""

import requests
import json
import pandas as pd
from datetime import datetime, timezone, timedelta
from pathlib import Path
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configuration
API_KEY = os.getenv('ODDS_API_KEY')
if not API_KEY:
    raise ValueError("ODDS_API_KEY not found in environment variables. Please set it in .env file or GitHub Secrets.")

ODDS_API_BASE_URL = "https://api.the-odds-api.com/v4/sports/icehockey_nhl/odds"

# Get project root directory (parent of scripts directory)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MASTER_ODDS_JSON_PATH = PROJECT_ROOT / 'data' / 'forward_prediction' / 'master_pregame_odds.json'
MASTER_CSV_PATH = PROJECT_ROOT / 'data' / 'forward_prediction' / 'master_nhl_pregame_matchwinner.csv'

# Team name mapping - TheOddsAPI uses full names
ODDS_API_TO_ABBREV = {
    'New Jersey Devils': 'NJD',
    'New York Islanders': 'NYI',
    'New York Rangers': 'NYR',
    'Philadelphia Flyers': 'PHI',
    'Pittsburgh Penguins': 'PIT',
    'Boston Bruins': 'BOS',
    'Buffalo Sabres': 'BUF',
    'Montréal Canadiens': 'MTL',
    'Montreal Canadiens': 'MTL',
    'Ottawa Senators': 'OTT',
    'Toronto Maple Leafs': 'TOR',
    'Carolina Hurricanes': 'CAR',
    'Florida Panthers': 'FLA',
    'Tampa Bay Lightning': 'TBL',
    'Washington Capitals': 'WSH',
    'Chicago Blackhawks': 'CHI',
    'Detroit Red Wings': 'DET',
    'Nashville Predators': 'NSH',
    'St Louis Blues': 'STL',
    'Calgary Flames': 'CGY',
    'Colorado Avalanche': 'COL',
    'Edmonton Oilers': 'EDM',
    'Vancouver Canucks': 'VAN',
    'Anaheim Ducks': 'ANA',
    'Dallas Stars': 'DAL',
    'Los Angeles Kings': 'LAK',
    'San Jose Sharks': 'SJS',
    'Columbus Blue Jackets': 'CBJ',
    'Minnesota Wild': 'MIN',
    'Winnipeg Jets': 'WPG',
    'Vegas Golden Knights': 'VGK',
    'Seattle Kraken': 'SEA',
    'Utah Hockey Club': 'UTA'
}


def fetch_odds_from_api():
    """Fetch current odds from TheOddsAPI for next 2 days"""
    
    # Set time range for next 2 days
    now = datetime.now(timezone.utc)
    two_days = now + timedelta(days=2)
    
    commence_from = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    commence_to = two_days.strftime("%Y-%m-%dT%H:%M:%SZ")
    
    params = {
        'apiKey': API_KEY,
        'regions': 'us',  # UK bookmakers
        'markets': 'h2h,spreads,totals',
        'oddsFormat': 'american',
        'commenceTimeFrom': commence_from,
        'commenceTimeTo': commence_to
    }
    
    print(f"Fetching odds from TheOddsAPI...")
    print(f"  Time range: {commence_from} to {commence_to}")
    response = requests.get(ODDS_API_BASE_URL, params=params)
    
    if response.status_code != 200:
        raise Exception(f"API request failed with status {response.status_code}: {response.text}")
    
    odds_data = response.json()
    print(f"  Retrieved odds for {len(odds_data)} games")
    
    # Check remaining API calls
    remaining = response.headers.get('x-requests-remaining')
    used = response.headers.get('x-requests-used')
    if remaining:
        print(f" API calls remaining: {remaining} (used: {used})")
    
    return odds_data

def parse_bookmaker_odds(bookmakers, home_team, away_team):
    """Extract average odds across all bookmakers, matching by team name not position"""

    h2h_odds = {'home': [], 'away': []}
    spread_odds = {'home': [], 'away': [], 'points': []}
    total_odds = {}  # Dictionary of {point: {'over': [], 'under': []}}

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
    
    # Calculate averages
    result = {}
    
    # H2H - convert to decimal and calculate implied probabilities
    if h2h_odds['home']:
        # Convert American odds to decimal
        home_decimal = [american_to_decimal(odd) for odd in h2h_odds['home']]
        away_decimal = [american_to_decimal(odd) for odd in h2h_odds['away']]
        
        # Average decimal odds
        result['h2h_home_decimal_avg'] = sum(home_decimal) / len(home_decimal)
        result['h2h_away_decimal_avg'] = sum(away_decimal) / len(away_decimal)
        
        # Convert to implied probabilities
        result['home_odds_prob_avg'] = 1 / result['h2h_home_decimal_avg']
        result['away_odds_prob_avg'] = 1 / result['h2h_away_decimal_avg']
        
        result['h2h_bookmaker_count'] = len(h2h_odds['home'])
    
    # Spreads - find most common point and convert to decimal
    if spread_odds['home']:
        # Find most common spread point
        from collections import Counter
        point_counts = Counter(spread_odds['points'])
        most_common_point = point_counts.most_common(1)[0][0]
        
        # Only average odds for that specific point
        filtered_home = []
        filtered_away = []
        for home_odd, away_odd, point in zip(spread_odds['home'], spread_odds['away'], spread_odds['points']):
            if point == most_common_point:
                filtered_home.append(home_odd)
                filtered_away.append(away_odd)
        
        if filtered_home:
            # Convert to decimal
            home_decimal = [american_to_decimal(odd) for odd in filtered_home]
            away_decimal = [american_to_decimal(odd) for odd in filtered_away]
            
            result['spread_home_decimal_avg'] = sum(home_decimal) / len(home_decimal)
            result['spread_away_decimal_avg'] = sum(away_decimal) / len(away_decimal)
            result['spread_point'] = most_common_point
            result['spread_bookmaker_count'] = len(filtered_home)
    
    # Totals - find most common total and average only those, convert to decimal
    if total_odds:
        # Find the total with most bookmakers offering it
        point_counts = {point: len(data['over']) for point, data in total_odds.items()}
        most_common_total = max(point_counts, key=point_counts.get)
        
        # Average only the most common total
        over_odds = total_odds[most_common_total]['over']
        under_odds = total_odds[most_common_total]['under']
        
        if over_odds and under_odds:
            # Convert to decimal
            over_decimal = [american_to_decimal(odd) for odd in over_odds]
            under_decimal = [american_to_decimal(odd) for odd in under_odds]
            
            result['total_over_decimal_avg'] = sum(over_decimal) / len(over_decimal)
            result['total_under_decimal_avg'] = sum(under_decimal) / len(under_decimal)
            result['total_point'] = most_common_total
            result['total_bookmaker_count'] = len(over_odds)
    
    return result


def american_to_decimal(american_odds):
    """Convert American odds to decimal odds"""
    if american_odds >= 0:
        return (american_odds / 100) + 1
    else:
        return (100 / abs(american_odds)) + 1


def pull_and_add_game_odds():
    """
    Main function: Pull odds from API, merge with predictions, and save everything
    No inputs, no outputs - just loads and saves files
    """
    
    current_date = datetime.now().strftime('%Y%m%d')
    daily_odds_path = PROJECT_ROOT / 'data' / 'forward_prediction' / f'nhl_pregame_odds_{current_date}.json'
    
    # Fetch odds from API
    try:
        odds_data = fetch_odds_from_api()
    except Exception as e:
        print(f"Failed to fetch odds: {e}")
        return
    
    if not odds_data:
        print("  No odds data returned from API")
        return
    
    # Process odds data
    processed_odds = {}
    odds_by_teams = {}  # For matching with predictions
    
    for game in odds_data:
        game_id = game['id']
        home_team = game['home_team']
        away_team = game['away_team']
        commence_time = game['commence_time']
        
        # Get abbreviations
        home_abbrev = ODDS_API_TO_ABBREV.get(home_team, home_team)
        away_abbrev = ODDS_API_TO_ABBREV.get(away_team, away_team)
        
        # Parse bookmaker odds - pass full team names for name-based matching
        bookmaker_odds = parse_bookmaker_odds(game.get('bookmakers', []), home_team, away_team)
        
        game_odds = {
            'odds_api_id': game_id,
            'home_team': home_team,
            'away_team': away_team,
            'home_abbrev': home_abbrev,
            'away_abbrev': away_abbrev,
            'commence_time': commence_time,
            'bookmakers': game.get('bookmakers', []),
            'averaged_odds': bookmaker_odds,
            'fetch_timestamp': datetime.now().isoformat()
        }
        
        processed_odds[game_id] = game_odds
        
        # Create lookup key for matching
        match_key = f"{home_abbrev}_{away_abbrev}_{commence_time[:10]}"
        odds_by_teams[match_key] = bookmaker_odds
    
    # Save daily odds JSON
    daily_odds_path.parent.mkdir(parents=True, exist_ok=True)
    with open(daily_odds_path, 'w') as f:
        json.dump(processed_odds, f, indent=2)
    print(f"Daily odds saved to: {daily_odds_path}")
    
    # Update master odds JSON
    master_odds_data = {}
    if MASTER_ODDS_JSON_PATH.exists():
        print(f"\nLoading existing master odds JSON from {MASTER_ODDS_JSON_PATH}...")
        with open(MASTER_ODDS_JSON_PATH, 'r') as f:
            master_odds_data = json.load(f)
    
    master_odds_data.update(processed_odds)
    
    MASTER_ODDS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MASTER_ODDS_JSON_PATH, 'w') as f:
        json.dump(master_odds_data, f, indent=2)
    print(f" Master odds JSON updated: {MASTER_ODDS_JSON_PATH} ({len(master_odds_data)} total records)")
    
    # Load and update master CSV with odds
    if not MASTER_CSV_PATH.exists():
        print(f"\n  Master CSV not found at {MASTER_CSV_PATH}")
        print("   Run generate_pregame_probabilities first to create predictions CSV")
        return
    
    master_csv = pd.read_csv(MASTER_CSV_PATH)
    print(f"  Loaded {len(master_csv)} predictions")
    
    # Add odds columns if they don't exist
    odds_columns = [
        'h2h_home_decimal_avg', 'h2h_away_decimal_avg', 
        'home_odds_prob_avg', 'away_odds_prob_avg', 'h2h_bookmaker_count',
        'spread_home_decimal_avg', 'spread_away_decimal_avg', 
        'spread_point', 'spread_bookmaker_count',
        'total_over_decimal_avg', 'total_under_decimal_avg', 
        'total_point', 'total_bookmaker_count'
    ]
    
    for col in odds_columns:
        if col not in master_csv.columns:
            master_csv[col] = None
    
# Match odds to predictions
    matches_found = 0
    
    for idx, row in master_csv.iterrows():
        # Use start_date_utc which has the actual date
        if 'start_date_utc' not in row or pd.isna(row['start_date_utc']):
            continue
        
        game_date = str(row['start_date_utc'])
        match_key = f"{row['home_abbrev']}_{row['away_abbrev']}_{game_date}"
        
        if match_key in odds_by_teams:
            odds = odds_by_teams[match_key]
            for col, value in odds.items():
                master_csv.at[idx, col] = value
            matches_found += 1
    
    # Save updated master CSV
    master_csv.to_csv(MASTER_CSV_PATH, index=False)
    print(f"   Matched {matches_found} games with odds data")
    
    # Also update today's daily CSV if it exists
    daily_csv_path = PROJECT_ROOT / 'data' / 'forward_prediction' / f'nhl_pregame_matchwinner_{current_date}.csv'
    if daily_csv_path.exists():
        daily_csv = pd.read_csv(daily_csv_path)
        
        for col in odds_columns:
            if col not in daily_csv.columns:
                daily_csv[col] = None
        
        daily_matches = 0
        for idx, row in daily_csv.iterrows():
            # Use start_date_utc which has the actual date
            if 'start_date_utc' not in row or pd.isna(row['start_date_utc']):
                continue
            
            game_date = str(row['start_date_utc'])
            match_key = f"{row['home_abbrev']}_{row['away_abbrev']}_{game_date}"
            
            if match_key in odds_by_teams:
                odds = odds_by_teams[match_key]
                for col, value in odds.items():
                    daily_csv.at[idx, col] = value
                daily_matches += 1
        
        daily_csv.to_csv(daily_csv_path, index=False)
        print(f"   Matched {daily_matches} games with odds data")
    
    print(f"\n Odds integration complete")


if __name__ == "__main__":
    pull_and_add_game_odds()