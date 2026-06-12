import pandas as pd
import numpy as np
import requests
from typing import Dict, List, Optional, Tuple
import time
from tqdm import tqdm
from datetime import datetime, timedelta
import gc
from pathlib import Path


# Get project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG = {
    'historic_path': PROJECT_ROOT / 'data' / 'historic_data' / 'nhl_historic_player_game_logs.parquet',  # Original historic data (never overwritten)
    'cache_path': PROJECT_ROOT / 'data' / 'historic_data' / 'nhl_historic_player_game_logs_cache.parquet',  # Active cache (continuously updated)
    'batch_size': 100,           # API calls before brief pause
    'save_interval': 500,        # Save progress every N games
    'api_base_url': 'https://api-web.nhle.com/v1',
    'use_compression': True,     # Compress output file
    'memory_efficient': True,    # Process in chunks to save RAM
    'api_delay': 0.5,           # Seconds between API calls
}

def extract_player_stats(game_data: Dict, team_type: str, game_meta: Dict) -> List[Dict]:
    """Extract all player statistics for one team in a game"""
    
    players_list = []
    team_stats = game_data.get('playerByGameStats', {}).get(team_type, {})
    team_info = game_data.get(team_type, {})
    opponent_type = 'homeTeam' if team_type == 'awayTeam' else 'awayTeam'
    opponent_info = game_data.get(opponent_type, {})
    
    # Base info for all players
    base_info = {
        'game_id': game_meta['game_id'],
        'game_date': game_meta['game_date'],
        'season': game_meta['season'],
        'game_type': game_meta['game_type'],
        'venue_name': game_meta.get('venue_name', ''),
        'game_state': game_data.get('gameState', ''),
        'team_id': team_info.get('id'),
        'team_abbrev': team_info.get('abbrev'),
        'team_score': team_info.get('score'),
        'is_home': 1 if team_type == 'homeTeam' else 0,
        'opponent_id': opponent_info.get('id'),
        'opponent_abbrev': opponent_info.get('abbrev'),
        'opponent_score': opponent_info.get('score'),
    }
    
    # Process skaters (forwards + defense)
    for position_group in ['forwards', 'defense']:
        for player in team_stats.get(position_group, []):
            player_dict = {
                **base_info,
                'player_id': player.get('playerId'),
                'player_name': player.get('name', {}).get('default', ''),
                'sweater_number': player.get('sweaterNumber'),
                'position': player.get('position'),
                'position_group': position_group,
                'goals': player.get('goals', 0),
                'assists': player.get('assists', 0),
                'points': player.get('points', 0),
                'plus_minus': player.get('plusMinus', 0),
                'pim': player.get('pim', 0),
                'hits': player.get('hits', 0),
                'power_play_goals': player.get('powerPlayGoals', 0),
                'shots_on_goal': player.get('sog', 0),
                'faceoff_win_pct': player.get('faceoffWinningPctg'),
                'toi': player.get('toi', ''),
                'blocked_shots': player.get('blockedShots', 0),
                'shifts': player.get('shifts', 0),
                'giveaways': player.get('giveaways', 0),
                'takeaways': player.get('takeaways', 0),
            }
            players_list.append(player_dict)
    
    # Process goalies
    for player in team_stats.get('goalies', []):
        player_dict = {
            **base_info,
            'player_id': player.get('playerId'),
            'player_name': player.get('name', {}).get('default', ''),
            'sweater_number': player.get('sweaterNumber'),
            'position': player.get('position'),
            'position_group': 'goalies',
            'saves': player.get('saves'),
            'shots_against': player.get('shotsAgainst'),
            'goals_against': player.get('goalsAgainst'),
            'save_pct': player.get('savePctg'),
            'toi': player.get('toi', ''),
            'decision': player.get('decision'),
            'even_strength_sa': player.get('evenStrengthShotsAgainst', ''),
            'power_play_sa': player.get('powerPlayShotsAgainst', ''),
            'shorthanded_sa': player.get('shorthandedShotsAgainst', ''),
        }
        players_list.append(player_dict)
    
    return players_list


def fetch_boxscore(game_id: str) -> Optional[Dict]:
    """Fetch boxscore data from NHL API"""
    try:
        url = f"{CONFIG['api_base_url']}/gamecenter/{game_id}/boxscore"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f" Failed to fetch game {game_id}: {str(e)}")
        return None


def process_single_game(game_id: str, game_date: str, season: str, 
                       game_type: str, venue_name: str = '') -> Optional[List[Dict]]:
    """Process one game and return all player data"""
    try:
        boxscore = fetch_boxscore(game_id)
        if not boxscore:
            return None
        
        game_meta = {
            'game_id': game_id,
            'game_date': game_date,
            'season': season,
            'game_type': game_type,
            'venue_name': venue_name,
        }
        
        # Extract both teams
        all_players = []
        all_players.extend(extract_player_stats(boxscore, 'awayTeam', game_meta))
        all_players.extend(extract_player_stats(boxscore, 'homeTeam', game_meta))
        
        return all_players
        
    except Exception as e:
        print(f" Failed game {game_id}: {str(e)}")
        return None


def get_schedule_for_date_range(start_date: str, end_date: str) -> List[Dict]:
    """Fetch NHL schedule for a date range and return game info"""
    games = []
    
    try:
        url = f"{CONFIG['api_base_url']}/schedule/{start_date}"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        # Parse schedule data
        for date_entry in data.get('gameWeek', []):
            for game in date_entry.get('games', []):
                game_info = {
                    'game_id': str(game['id']),
                    'game_date': game['gameDate'][:10],  # Extract YYYY-MM-DD
                    'season': str(game['season']),
                    'game_type': str(game['gameType']),
                    'venue_name': game.get('venue', {}).get('default', ''),
                }
                games.append(game_info)
        
        print(f" Found {len(games)} games starting from {start_date}")
        return games
        
    except Exception as e:
        print(f"  Failed to fetch schedule: {str(e)}")
        return []


def get_games_since_date(start_date: str) -> List[Dict]:
    """Get all games from start_date to today"""
    all_games = []
    current_date = datetime.strptime(start_date, '%Y-%m-%d')
    today = datetime.now()
    
    print(f" Fetching games from {start_date} to {today.strftime('%Y-%m-%d')}")
    
    # Fetch schedule in weekly chunks
    while current_date <= today:
        date_str = current_date.strftime('%Y-%m-%d')
        games = get_schedule_for_date_range(date_str, date_str)
        all_games.extend(games)
        
        # Move to next week
        current_date += timedelta(days=7)
        time.sleep(0.3)  # Be nice to the API
    
    # Remove duplicates based on game_id
    unique_games = {game['game_id']: game for game in all_games}
    games_list = list(unique_games.values())
    
    print(f" Total unique games found: {len(games_list)}")
    return games_list


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Optimize DataFrame data types to reduce memory usage"""
    
    # Integer columns that can be downcast
    int_cols = ['team_id', 'opponent_id', 'team_score', 'opponent_score',
                'sweater_number', 'goals', 'assists', 'points', 'pim', 'hits',
                'power_play_goals', 'shots_on_goal', 'blocked_shots', 'shifts',
                'giveaways', 'takeaways', 'saves', 'shots_against', 'goals_against']
    
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').astype('Int16')
    
    # Boolean column
    if 'is_home' in df.columns:
        df['is_home'] = df['is_home'].astype('int8')
    
    # Float columns
    float_cols = ['plus_minus', 'faceoff_win_pct', 'save_pct']
    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').astype('float32')
    
    # Category columns (save memory for repeated strings)
    cat_cols = ['team_abbrev', 'opponent_abbrev', 'position', 'position_group',
                'venue_name', 'game_state', 'decision', 'game_type']
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype('category')
    
    return df


def update_player_game_logs_cache(use_cache: bool = True, 
                                   save_cache: bool = True) -> pd.DataFrame:
    """
    Update player game logs cache with new games
    
    Files:
    ------
    - historic_path: Original historic data (NEVER overwritten)
    - cache_path: Active working cache (continuously updated, most up-to-date)
    
    Parameters:
    -----------
    use_cache : bool
        If True, load existing cache. If False, load from historic_path
    save_cache : bool
        If True, save updated data to cache_path
    
    Returns:
    --------
    pd.DataFrame with player game logs
    """
    
    historic_path = Path(CONFIG['historic_path'])
    cache_path = Path(CONFIG['cache_path'])
    
    # Step 1: Load existing data
    if use_cache and cache_path.exists():
        # Load from cache (most up-to-date)
        print(f" Loading existing CACHE from {cache_path}")
        df = pd.read_parquet(cache_path)
        print(f"   Loaded {len(df):,} records")
        print(f"   Date range: {df['game_date'].min()} to {df['game_date'].max()}")
        
    elif historic_path.exists():
        # Load from historic (original baseline)
        print(f" Loading HISTORIC data from {historic_path}")
        df = pd.read_parquet(historic_path)
        print(f"   Loaded {len(df):,} records")
        print(f"   Date range: {df['game_date'].min()} to {df['game_date'].max()}")
        
    else:
        print(" No existing data found, starting fresh")
        df = pd.DataFrame()
    
    # Get metadata from loaded data
    if not df.empty:
        last_date = df['game_date'].max()
        print(f"   Most recent game: {last_date}")
        existing_game_ids = set(df['game_id'].unique())
    else:
        last_date = None
        existing_game_ids = set()
    
    # Step 2: Fetch games from NHL API
    if last_date:
        start_date = (pd.to_datetime(last_date) + timedelta(days=1)).strftime('%Y-%m-%d')
    else:
        # If no data, start from beginning of current season
        today = datetime.now()
        if today.month >= 10:  # Season starts in October
            season_start = f"{today.year}-10-01"
        else:
            season_start = f"{today.year - 1}-10-01"
        start_date = season_start
    
    print(f" Fetching new games from NHL API starting {start_date}")
    all_games = get_games_since_date(start_date)
    
    # Filter out games already in cache
    games_to_process = [g for g in all_games if g['game_id'] not in existing_game_ids]
    
    print(f"\n Games to process: {len(games_to_process)}")
    
    if len(games_to_process) == 0:
        print(" Cache is already up to date!")
        if save_cache and not df.empty:
            # Still save to cache to ensure latest format
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(
                cache_path,
                index=False,
                compression='gzip' if CONFIG['use_compression'] else None
            )
            print(f" Cache saved to {cache_path}")
        return df
    
    # Step 3: Process new games
    print(f"\n Processing {len(games_to_process)} new games...")
    all_player_data = []
    failed_games = []
    processed_count = 0
    
    for i, game_info in enumerate(tqdm(games_to_process, desc="Extracting player logs")):
        # Extract game info
        game_id = game_info['game_id']
        game_date = game_info.get('game_date', '')
        season = game_info.get('season', '')
        game_type = game_info.get('game_type', '')
        venue_name = game_info.get('venue_name', '')
        
        # Process game
        player_data = process_single_game(game_id, game_date, season, game_type, venue_name)
        
        if player_data:
            all_player_data.extend(player_data)
            processed_count += 1
        else:
            failed_games.append(game_id)
        
        # Periodic save (for resume capability)
        if (i + 1) % CONFIG['save_interval'] == 0 and all_player_data:
            temp_df = pd.DataFrame(all_player_data)
            temp_path = str(cache_path) + '.temp'
            temp_df.to_parquet(temp_path, index=False)
            print(f"\n Progress saved: {len(all_player_data)} records from {processed_count} games")
            
            # Memory management
            if CONFIG['memory_efficient']:
                gc.collect()
        
        # Brief pause to be respectful to API
        if (i + 1) % CONFIG['batch_size'] == 0:
            time.sleep(CONFIG['api_delay'])
    
    # Step 4: Combine with existing data
    print(f"\n Processing complete!")
    print(f"   Successfully processed: {processed_count}/{len(games_to_process)} games")
    print(f"   Failed games: {len(failed_games)}")
    
    if all_player_data:
        new_df = pd.DataFrame(all_player_data)
        new_df = optimize_dtypes(new_df)
        
        # Combine with existing data
        if not df.empty:
            combined_df = pd.concat([df, new_df], ignore_index=True)
            print(f"\n Combined dataset:")
            print(f"   Previous records: {len(df):,}")
            print(f"   New records: {len(new_df):,}")
            print(f"   Total records: {len(combined_df):,}")
        else:
            combined_df = new_df
            print(f"\n New dataset: {len(combined_df):,} records")
        
        # Remove any duplicates (game_id + player_id should be unique)
        before_dedup = len(combined_df)
        combined_df = combined_df.drop_duplicates(subset=['game_id', 'player_id'], keep='last')
        after_dedup = len(combined_df)
        if before_dedup > after_dedup:
            print(f"   Removed {before_dedup - after_dedup} duplicate records")
        
        # Sort by date and game_id
        combined_df = combined_df.sort_values(['game_date', 'game_id']).reset_index(drop=True)
        
        # Step 5: Save to cache if requested
        if save_cache:
            # Ensure directory exists
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            
            combined_df.to_parquet(
                cache_path,
                index=False,
                compression='gzip' if CONFIG['use_compression'] else None
            )
            
            print(f" Saved to CACHE: {cache_path}")
            print(f"   File size: {combined_df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
            print(f"   Unique players: {combined_df['player_id'].nunique():,}")
            print(f"   Date range: {combined_df['game_date'].min()} to {combined_df['game_date'].max()}")
            print(f"\n  NOTE: Historic file ({historic_path}) is preserved and not overwritten")
        
        # Save failed games if any
        if failed_games and save_cache:
            failed_path = cache_path.parent / 'failed_games.csv'
            pd.DataFrame({'game_id': failed_games}).to_csv(failed_path, index=False)
            print(f"\n  {len(failed_games)} failed games logged to {failed_path}")
        
        return combined_df
    else:
        print(" No new data extracted!")
        return df if not df.empty else pd.DataFrame()

