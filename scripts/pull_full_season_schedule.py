# fetch_full_season_schedule.py
"""
Fetch complete NHL season schedule including all remaining games
"""

import requests
import pandas as pd
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict



# fetch_full_season_schedule.py (DEBUGGING VERSION)

def fetch_season_schedule(season='20242025', start_date=None, end_date=None):
    """
    Fetch complete NHL schedule for a season
    
    WITH DEBUGGING to find why we're getting too many games
    """
    
    # [Previous code remains the same until the game extraction loop]
    
    print(f"Fetching NHL schedule from {start_date.date()} to {end_date.date()}...")
    
    all_games = []
    current_date = start_date
    game_ids_seen = set()  # ADDED: Track duplicates
    
    total_days = (end_date - start_date).days
    pbar = tqdm(total=total_days, desc="Fetching schedule")
    
    while current_date <= end_date:
        date_str = current_date.strftime('%Y-%m-%d')
        url = f"https://api-web.nhle.com/v1/schedule/{date_str}"
        
        try:
            response = requests.get(url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                game_week = data.get('gameWeek', [])
                
                # DEBUG: Print what we're getting
                daily_games_found = 0
                
                for day in game_week:
                    day_date = day.get('date', '')
                    games = day.get('games', [])
                    
                    for game in games:
                        game_id = game.get('id')
                        
                        # CRITICAL FIX: Skip duplicates
                        if game_id in game_ids_seen:
                            continue
                        
                        game_type = game.get('gameType', 0)
                        
                        if game_type in [2, 3]:  # Regular season or playoffs
                            start_time = datetime.fromisoformat(
                                game["startTimeUTC"].replace("Z", "+00:00")
                            )
                            
                            # ADDED: Only include games in our date range
                            if start_date <= start_time <= end_date:
                                all_games.append({
                                    'game_id': game_id,
                                    'season': season,
                                    'game_type': game_type,
                                    'game_date': start_time.date().isoformat(),
                                    'start_time_utc': start_time.time().isoformat(),
                                    'home_team': game['homeTeam']['abbrev'],
                                    'away_team': game['awayTeam']['abbrev'],
                                    'home_id': game['homeTeam']['id'],
                                    'away_id': game['awayTeam']['id'],
                                    'venue': game.get('venue', {}).get('default', 'Unknown'),
                                    'is_playoff': (game_type == 3),
                                    'start_datetime': start_time
                                })
                                
                                game_ids_seen.add(game_id)
                                daily_games_found += 1
                
                # DEBUG OUTPUT (only show if games found)
                if daily_games_found > 15:  # More than ~half the league playing
                    print(f"\n⚠️  {date_str}: Found {daily_games_found} games (suspicious)")
        
        except Exception as e:
            print(f"\nError fetching {date_str}: {e}")
        
        current_date += timedelta(days=1)
        pbar.update(1)
    
    pbar.close()
    
    # FINAL CHECK: Remove duplicates by game_id
    if all_games:
        df = pd.DataFrame(all_games)
        
        print(f"\nBefore deduplication: {len(df)} games")
        print(f"Unique game IDs: {df['game_id'].nunique()}")
        
        # Remove duplicates
        df = df.drop_duplicates(subset='game_id', keep='first')
        
        print(f"After deduplication: {len(df)} games")
        
        # Sort by date
        df = df.sort_values('start_datetime').reset_index(drop=True)
        
        # VALIDATION: Check for unreasonable results
        games_per_day = df.groupby('game_date').size()
        max_games_per_day = games_per_day.max()
        
        print(f"\nValidation:")
        print(f"  Date range: {df['game_date'].min()} to {df['game_date'].max()}")
        print(f"  Max games in one day: {max_games_per_day}")
        print(f"  Regular season: {(df['game_type'] == 2).sum()} games")
        print(f"  Playoffs: {(df['game_type'] == 3).sum()} games")
        
        if max_games_per_day > 16:  # NHL typically has max ~16 games per day
            print(f"  ⚠️  WARNING: {max_games_per_day} games in one day is suspicious")
        
        if len(df) > 800:  # Remaining games shouldn't exceed this
            print(f"  ⚠️  WARNING: {len(df)} remaining games seems too high")
            print(f"  Expected: ~600-700 games remaining in January 2026")
        
        return df
    else:
        return pd.DataFrame()


def get_remaining_schedule(include_playoffs=False):
    """
    Get all remaining games from today through end of season
    """
    
    # Current date (January 2026)
    now = datetime.now(timezone.utc)
    
    # We're in 2025-2026 season
    season = "20252026"
    
    print(f"Current season: {season[:4]}-{season[4:]} (today: {now.date()})")
    
    # Fetch from today onward
    start_date = now
    
    # End date
    if include_playoffs:
        end_date = datetime(2026, 6, 30, tzinfo=timezone.utc)
    else:
        end_date = datetime(2026, 4, 20, tzinfo=timezone.utc)
    
    print(f"Fetching games from {start_date.date()} to {end_date.date()}")
    
    # Fetch schedule
    df = fetch_season_schedule(season, start_date, end_date)
    
    if df.empty:
        return df
    
    # Filter to games that haven't started yet
    df = df[df['start_datetime'] > now].copy()
    
    # Clean up
    df = df.drop(columns=['start_datetime'])
    
    print(f"\n📅 Remaining games: {len(df)}")
    
    # Expected range check
    expected_remaining = 1312 * 0.5  # Roughly half the season
    if abs(len(df) - expected_remaining) > 300:
        print(f"⚠️  Expected ~{expected_remaining:.0f} games, got {len(df)}")
    
    return df

def get_completed_games(season='20252026'):
    """
    Get all completed games in the current season
    (Useful for getting current standings)
    
    Returns:
    --------
    DataFrame with completed games
    """
    
    now = datetime.now(timezone.utc)
    
    # Start of season
    year = int(season[:4])
    start_date = datetime(year, 10, 1, tzinfo=timezone.utc)
    
    # Today
    end_date = now
    
    print(f"Fetching completed games for {season[:4]}-{season[4:]}...")
    
    # Fetch schedule
    df = fetch_season_schedule(season, start_date, end_date)
    
    if df.empty:
        return df
    
    # Only keep games that have already started
    df = df[df['start_datetime'] <= now].copy()
    
    # Clean up
    df = df.drop(columns=['start_datetime'])
    
    print(f"✅ Found {len(df)} completed games")
    
    return df


def save_schedule_cache(df, filename='remaining_schedule.parquet'):
    """
    Save schedule to cache file
    """
    output_path = Path('../data/schedules') / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_parquet(output_path, index=False)
    print(f"💾 Saved to: {output_path}")


def load_schedule_cache(filename='remaining_schedule.parquet'):
    """
    Load schedule from cache
    """
    cache_path = Path('../data/schedules') / filename
    
    if not cache_path.exists():
        print(f"Cache not found: {cache_path}")
        return None
    
    df = pd.read_parquet(cache_path)
    print(f"📂 Loaded {len(df)} games from cache")
    
    return df


# fetch_full_season_schedule.py (COMPLETE FIX FOR STANDINGS)

def get_current_standings_from_api(season='20252026'):
    """
    Get current NHL standings from API
    
    FIXED: Use correct NHL API endpoint for standings
    """
    
    # Try multiple API endpoints (NHL has changed these before)
    endpoints = [
        f"https://api-web.nhle.com/v1/standings/{season}",
        f"https://api-web.nhle.com/v1/standings/now",
        f"https://api-web.nhle.com/v1/standings-season",
    ]
    
    print("Fetching current standings from NHL API...")
    
    for url in endpoints:
        try:
            print(f"  Trying: {url}")
            response = requests.get(url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                standings = {}
                
                # Try parsing different API response formats
                
                # Format 1: /v1/standings/{season} or /v1/standings/now
                if 'standings' in data:
                    for team_data in data.get('standings', []):
                        team_abbrev = team_data.get('teamAbbrev', {})
                        if isinstance(team_abbrev, dict):
                            team_abbrev = team_abbrev.get('default', '')
                        
                        points = team_data.get('points', 0)
                        
                        if team_abbrev:
                            standings[team_abbrev] = points
                
                # Format 2: Direct team list
                elif 'data' in data:
                    for team_data in data.get('data', []):
                        team_abbrev = team_data.get('triCode', '') or team_data.get('teamAbbrev', '')
                        points = team_data.get('points', 0)
                        
                        if team_abbrev:
                            standings[team_abbrev] = points
                
                if standings:
                    print(f"  ✅ Success! Loaded standings for {len(standings)} teams")
                    return standings
                else:
                    print(f"  ⚠️  Got 200 response but couldn't parse standings")
            
            elif response.status_code == 404:
                print(f"  404 - endpoint not found, trying next...")
            else:
                print(f"  Status {response.status_code}, trying next...")
        
        except Exception as e:
            print(f"  Error: {e}")
    
    # All endpoints failed
    print(f"\n❌ All API endpoints failed. Using fallback...")
    return {}


def calculate_standings_from_schedule(completed_games_df):
    """
    Calculate current standings from completed games
    Fallback method when API fails
    
    Parameters:
    -----------
    completed_games_df : DataFrame
        Games that have already been completed
        Must have: home_team, away_team, home_score, away_score, game_state
    
    Returns:
    --------
    dict: {team_abbrev: points}
    """
    
    print("Calculating standings from completed games...")
    
    standings = defaultdict(int)
    
    for _, game in completed_games_df.iterrows():
        home_team = game['home_team']
        away_team = game['away_team']
        
        # Skip games that haven't finished
        game_state = game.get('gameState', '')
        if game_state not in ['OFF', 'FINAL']:  # OFF = Official final
            continue
        
        home_score = game.get('home_score', 0)
        away_score = game.get('away_score', 0)
        
        # Determine if OT/SO (check period_descriptor or game details)
        period_descriptor = game.get('period_descriptor', 'REG')
        went_to_ot = period_descriptor in ['OT', 'SO']
        
        # Award points
        if home_score > away_score:
            # Home win
            standings[home_team] += 2
            if went_to_ot:
                standings[away_team] += 1  # Loser point
        elif away_score > home_score:
            # Away win
            standings[away_team] += 2
            if went_to_ot:
                standings[home_team] += 1  # Loser point
    
    print(f"  Calculated standings for {len(standings)} teams")
    
    return dict(standings)


def get_current_standings(season='20252026', use_cache_fallback=True):
    """
    Get current NHL standings
    
    Tries in order:
    1. NHL API
    2. Calculate from cache
    3. Error
    
    Parameters:
    -----------
    season : str
        Season in format '20252026'
    use_cache_fallback : bool
        If True, fall back to calculating from cached games if API fails
    
    Returns:
    --------
    dict: {team_abbrev: points}
    """
    
    # Try API first
    standings = get_current_standings_from_api(season)
    
    if standings:
        return standings
    
    # API failed - try fallback
    if use_cache_fallback:
        print("\nAPI failed. Calculating standings from cached game data...")
        
        from pathlib import Path
        cache_path = Path('../data/historic_data/complete_data_cache.parquet')
        
        if not cache_path.exists():
            raise FileNotFoundError("Cannot calculate standings: no cache file found")
        
        # Load cache
        df = pd.read_parquet(cache_path)
        
        # Get current season games
        current_season_int = int(season)
        season_games = df[df['season'] == current_season_int].copy()
        
        if season_games.empty:
            raise ValueError(f"No games found for season {season}")
        
        # Calculate standings
        standings = calculate_standings_from_schedule(season_games)
        
        return standings
    
    else:
        raise RuntimeError("Could not fetch standings from API and fallback disabled")


if __name__ == "__main__":
    # Example usage
    
    print("="*70)
    print("NHL Schedule Fetcher")
    print("="*70)
    
    # Option 1: Get remaining schedule from today
    print("\n1. Fetching remaining regular season games...")
    remaining = get_remaining_schedule(include_playoffs=False)
    
    if not remaining.empty:
        print("\nSample of remaining games:")
        print(remaining[['game_date', 'home_team', 'away_team', 'venue']].head(10))
        
        # Save to cache
        save_schedule_cache(remaining, 'remaining_schedule.parquet')
    
    # Option 2: Get current standings
    print("\n2. Fetching current standings...")
    standings = get_current_standings_from_api()
    
    if standings:
        # Sort by points
        sorted_standings = sorted(standings.items(), key=lambda x: x[1], reverse=True)
        
        print("\nCurrent Standings (Top 10):")
        print(f"{'Team':<10} {'Points':<10}")
        print("-" * 20)
        for team, points in sorted_standings[:10]:
            print(f"{team:<10} {points:<10}")
    
    # Option 3: Get completed games (alternative way to calculate standings)
    print("\n3. Fetching completed games (for validation)...")
    completed = get_completed_games()
    
    if not completed.empty:
        print(f"\nCompleted games: {len(completed)}")
        print(f"Date range: {completed['game_date'].min()} to {completed['game_date'].max()}")