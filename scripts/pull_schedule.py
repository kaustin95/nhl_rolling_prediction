import requests
import pandas as pd
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Get project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Configuration - should match your pull_historic.py
CACHE_PATH = PROJECT_ROOT / 'data' / 'historic_data' / 'nhl_historic_match_complete_data_cache.parquet'

def pull_schedule():
    # fetch the current schedule
    url = "https://api-web.nhle.com/v1/schedule/now"
    resp = requests.get(url)
    data = resp.json()

    now = datetime.now(timezone.utc)
    cutoff = now + timedelta(hours=48)

    games_by_date = data.get("gameWeek", [])

    # flatten schedule into list of games
    games = []
    for day in games_by_date:
        for g in day.get("games", []):
            dt = datetime.fromisoformat(g["startTimeUTC"].replace("Z", "+00:00"))
            # keep only games within next 48h
            if now <= dt <= cutoff:
                games.append({
                    "game_id": g.get("id"),
                    "game_type": g.get("gameType"),
                    "venue": g.get("venue", {}).get("default"),
                    "start_date_utc": dt.date().isoformat(),
                    "start_time_utc": dt.time().strftime("%H:%M:%S"),
                    "home_id": g['homeTeam']['id'],
                    "home_abbrev": g["homeTeam"]["abbrev"],
                    "away_id": g['awayTeam']['id'],
                    "away_abbrev": g["awayTeam"]["abbrev"],
                    "start_dt_utc": dt  # keep for sorting
                })

    df = pd.DataFrame(games)

    if df.empty:
        return pd.DataFrame()  # no games in next 48h

    # sort by datetime
    df = df.sort_values("start_dt_utc")

    # dict to store next game per team
    next_game = {}
    for _, row in df.iterrows():
        for team in [row["home_abbrev"], row["away_abbrev"]]:
            if team not in next_game:
                next_game[team] = row

    # convert back to DataFrame
    df_next = pd.DataFrame(next_game).T.reset_index()
    df_next = df_next.rename(columns={"index": "team"})
    df_next = df_next.drop(columns="start_dt_utc")

    # drop duplicate game_id's but keep first occurrence
    df_next = df_next.drop_duplicates(subset=['game_id'], keep='first')

    return df_next


def get_latest_elo_ratings():
    """
    Extract the latest Elo rating for each team from the cached data
    
    Returns: Dictionary mapping team abbreviation to current Elo rating
    """
    cache_path = Path(CACHE_PATH)
    
    if not cache_path.exists():
        print(f"Warning: Cache file not found at {CACHE_PATH}")
        print("Run process_historical_data() first to create the cache")
        return {}
    
    # Load the cached data
    df = pd.read_parquet(CACHE_PATH)
    
    # Get the current season (or most recent season in data)
    current_season = df['season'].max()
    current_season_games = df[df['season'] == current_season]
    
    # Get the max game_id (most recent games)
    max_game_id = current_season_games['game_id'].max()
    
    # Dictionary to store latest Elo for each team
    team_elos = {}
    
    # Get all unique teams
    all_teams = pd.concat([
        current_season_games['home_team'],
        current_season_games['away_team']
    ]).unique()
    
    for team in all_teams:
        # Get all games for this team
        home_games = current_season_games[current_season_games['home_team'] == team]
        away_games = current_season_games[current_season_games['away_team'] == team]
        
        # Combine all games and get the most recent one by game_id
        team_games = []
        
        if not home_games.empty:
            for _, game in home_games.iterrows():
                team_games.append({
                    'game_id': game['game_id'],
                    'postgame_elo': game['home_postgame_elo']
                })
        
        if not away_games.empty:
            for _, game in away_games.iterrows():
                team_games.append({
                    'game_id': game['game_id'],
                    'postgame_elo': game['away_postgame_elo']
                })
        
        if team_games:
            # Sort by game_id and get the most recent
            team_games = sorted(team_games, key=lambda x: x['game_id'], reverse=True)
            team_elos[team] = team_games[0]['postgame_elo']
    
    print(f"Loaded Elo ratings for {len(team_elos)} teams from cache")
    return team_elos


def add_elo(df_schedule):
    """
    Add Elo ratings to the schedule dataframe
    
    Parameters:
    - df_schedule: DataFrame with columns 'home_abbrev' and 'away_abbrev'
    
    Returns: DataFrame with added columns 'home_elo_pre' and 'away_elo_pre'
    """
    if df_schedule.empty:
        return df_schedule
    
    # Get latest Elo ratings for all teams
    team_elos = get_latest_elo_ratings()
    
    # Add Elo columns
    df_schedule['home_elo_pre'] = df_schedule['home_abbrev'].map(team_elos)
    df_schedule['away_elo_pre'] = df_schedule['away_abbrev'].map(team_elos)
    
    # Check for any missing Elo ratings
    missing_home = df_schedule[df_schedule['home_elo_pre'].isna()]['home_abbrev'].unique()
    missing_away = df_schedule[df_schedule['away_elo_pre'].isna()]['away_abbrev'].unique()
    
    if len(missing_home) > 0 or len(missing_away) > 0:
        print(f"Warning: Missing Elo ratings for teams: {list(set(list(missing_home) + list(missing_away)))}")
        print("These teams may be new or not in the cached data")
        # Fill missing values with league mean (1505)
        df_schedule['home_elo_pre'] = df_schedule['home_elo_pre'].fillna(1505)
        df_schedule['away_elo_pre'] = df_schedule['away_elo_pre'].fillna(1505)

    
    return df_schedule


def get_schedule_with_elo():
    """
    Convenience function to pull schedule and add Elo ratings in one call
    
    Returns: DataFrame with schedule and Elo ratings
    """
    print("Pulling upcoming schedule...")
    df_schedule = pull_schedule()
    
    if df_schedule.empty:
        print("No upcoming games in next 48 hours")
        return df_schedule
    
    print("Adding Elo ratings...")
    df_schedule = add_elo(df_schedule)
    
    print(f"Found {len(df_schedule)} upcoming games")
    return df_schedule


# Usage
if __name__ == "__main__":
    # Option 1: Get schedule with Elo in one step
    df = get_schedule_with_elo()
    print(df[['home_abbrev', 'away_abbrev', 'home_elo_pre', 'away_elo_pre', 'start_date_utc']])
    
    # Option 2: Do it step by step
    # df_schedule = pull_schedule()
    # df_schedule = add_elo(df_schedule)