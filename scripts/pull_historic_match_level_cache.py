import pandas as pd
import requests
import numpy as np
from datetime import datetime, timedelta, timezone
from pathlib import Path


# Get project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Configuration
HISTORIC_DATA_PATH = PROJECT_ROOT / 'data' / 'historic_data' / 'nhl_historic_match_data_ending_june25.parquet'
CACHE_PATH = PROJECT_ROOT / 'data' / 'historic_data' / 'nhl_historic_match_complete_data_cache.parquet'

# NHL Teams (32 teams as of 2025-26 season)
NHL_TEAMS = {
    'ANA', 'BOS', 'BUF', 'CAR', 'CBJ', 'CGY', 'CHI', 'COL',
    'DAL', 'DET', 'EDM', 'FLA', 'LAK', 'MIN', 'MTL', 'NJD',
    'NSH', 'NYI', 'NYR', 'OTT', 'PHI', 'PIT', 'SEA', 'SJS',
    'STL', 'TBL', 'TOR', 'UTA', 'VAN', 'VGK', 'WPG', 'WSH'
}


def pull_historic_data():
    """Load the original historic data (2013 to start of 2024-25 season)"""
    df = pd.read_parquet(HISTORIC_DATA_PATH)
    return df


def load_cached_data():
    """Load cached complete data if it exists"""
    cache_path = Path(CACHE_PATH)
    if cache_path.exists():
        print(f"Loading cached data from {CACHE_PATH}")
        return pd.read_parquet(CACHE_PATH)
    return None


def save_cached_data(df):
    """Save complete data to cache"""
    cache_path = Path(CACHE_PATH)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE_PATH, index=False)
    print(f"Saved updated data to {CACHE_PATH}")


def get_last_game_info(df):
    """
    Get the date and game_id of the last NHL game in the dataset
    Filters to NHL teams only to avoid using Olympic/international games
    
    Returns: (max_date, max_game_id) tuple or (None, None)
    """
    if df is None or df.empty:
        return None, None
    
    # Filter to NHL games only
    nhl_games = df[
        df['home_team'].isin(NHL_TEAMS) & 
        df['away_team'].isin(NHL_TEAMS)
    ].copy()
    
    if nhl_games.empty:
        return None, None
    
    max_date = pd.to_datetime(nhl_games['date']).max()
    
    # Get all NHL games on the max date
    games_on_max_date = nhl_games[pd.to_datetime(nhl_games['date']) == max_date]
    
    # Get the max game_id from those games
    max_game_id = games_on_max_date['game_id'].max()
    
    return max_date, max_game_id


def pull_finished_games_since_date(start_date=None, last_game_id=None):
    """
    Pull finished games from start_date to now, excluding games up to last_game_id
    If start_date is None, pulls from start of 2024-25 season
    
    Parameters:
    - start_date: datetime.date object or None
    - last_game_id: int, the last game_id we already have (to avoid duplicates)
    """
    season = "20252026"
    
    if start_date is None:
        season_start = datetime(2024, 10, 1, tzinfo=timezone.utc)
        print("Fetching all games from start of 2024-25 season...")
    else:
        # Start from the same date as last game (in case there are more games that day)
        season_start = datetime.combine(start_date, datetime.min.time())
        season_start = season_start.replace(tzinfo=timezone.utc)
        print(f"Fetching games since {season_start.date()} (after game_id {last_game_id})...")
    
    now = datetime.now(timezone.utc)
    
    # If start date is in the future, return empty
    if season_start > now:
        print("No new games to fetch")
        return pd.DataFrame()
    
    games = []
    seen_game_ids = set()
    
    # Iterate through each week from start to now
    current_date = season_start
    
    while current_date <= now:
        url = f"https://api-web.nhle.com/v1/schedule/{current_date.date().isoformat()}"
        
        try:
            resp = requests.get(url)
            data = resp.json()
            
            for day in data.get("gameWeek", []):
                for g in day.get("games", []):
                    game_id = g.get("id")
                    if game_id in seen_game_ids:
                        continue
                    
                    # Skip if this game_id is less than or equal to our last game_id
                    if last_game_id is not None and game_id <= last_game_id:
                        continue
                    
                    dt = datetime.fromisoformat(g["startTimeUTC"].replace("Z", "+00:00"))
                    
                    # Only finished games up to now
                    if dt > now or g.get("gameState") not in ["OFF", "FINAL"]:
                        continue
                    
                    # Filter to NHL teams only (exclude Olympics, international, etc.)
                    home_abbrev = g["homeTeam"]["abbrev"]
                    away_abbrev = g["awayTeam"]["abbrev"]
                    
                    if home_abbrev not in NHL_TEAMS or away_abbrev not in NHL_TEAMS:
                        continue  # Skip non-NHL games
                    
                    seen_game_ids.add(game_id)
                    
                    # Determine finish type
                    periods = g.get("periodDescriptor", {}).get("number", 3)
                    period_type = g.get("periodDescriptor", {}).get("periodType", "REG")
                    
                    if period_type == "SO":
                        finish = "SO"
                    elif periods > 3 or period_type == "OT":
                        finish = "OT"
                    else:
                        finish = "REG"
                    
                    # GET THE SCORES
                    home_score = g.get("homeTeam", {}).get("score", 0)
                    away_score = g.get("awayTeam", {}).get("score", 0)
                    
                    games.append({
                        "game_id": game_id,
                        "game_type": g.get("gameType"),
                        "venue": g.get("venue", {}).get("default"),
                        "start_date_utc": dt.date().isoformat(),
                        "start_time_utc": dt.time().strftime("%H:%M:%S"),
                        "home_id": g['homeTeam']['id'],
                        "home_abbrev": home_abbrev,
                        "home_score": home_score,
                        "away_id": g['awayTeam']['id'],
                        "away_abbrev": away_abbrev,
                        "away_score": away_score,
                        "finish_type": finish
                    })
        except Exception as e:
            # Silently continue on errors (likely just no games that day)
            pass
        
        # Move forward by 7 days (each API call returns a week)
        current_date += timedelta(days=7)
    
    print(f"Fetched {len(games)} new games")
    return pd.DataFrame(games)


class NHLElo:
    def __init__(self, k_factor=6, home_ice_advantage=50, playoff_multiplier=1.25, 
                 carryover=0.7, league_mean=1505):
        """
        Initialize NHL Elo rating system based on 538 methodology
        
        Parameters:
        - k_factor: Base rating change speed (538 uses 6)
        - home_ice_advantage: Elo bonus for home team (538 uses 50)
        - playoff_multiplier: Increases EloDiff impact in playoffs (538 uses 1.25)
        - carryover: Percentage of rating retained season-to-season (538 uses 0.7)
        - league_mean: Average Elo rating (538 uses 1505)
        """
        self.k_factor = k_factor
        self.home_ice = home_ice_advantage
        self.playoff_mult = playoff_multiplier
        self.carryover = carryover
        self.league_mean = league_mean
        
        # Store current ratings for all teams
        self.ratings = {}
        
    def initialize_team(self, team, rating=None):
        """Initialize a team's Elo rating"""
        if rating is None:
            rating = self.league_mean
        self.ratings[team] = rating
    
    def get_rating(self, team):
        """Get current Elo rating for a team"""
        if team not in self.ratings:
            self.initialize_team(team)
        return self.ratings[team]
    
    def set_rating(self, team, rating):
        """Set a team's Elo rating (used for loading historical ratings)"""
        self.ratings[team] = rating
    
    def calculate_win_probability(self, team_a_elo, team_b_elo, is_playoff=False):
        """
        Calculate Team A's win probability
        
        Formula: Pr(A) = 1 / (10^(-EloDiff/400) + 1)
        """
        elo_diff = team_a_elo - team_b_elo
        
        if is_playoff:
            elo_diff *= self.playoff_mult
        
        win_prob = 1 / (10 ** (-elo_diff / 400) + 1)
        return win_prob
    
    def margin_of_victory_multiplier(self, margin):
        """
        Calculate margin of victory adjustment
        
        Formula: 0.6686 * ln(margin) + 0.8048
        """
        if margin <= 0:
            return 0
        return 0.6686 * np.log(margin) + 0.8048
    
    def autocorrelation_adjustment(self, winner_elo_diff):
        """
        Adjust for autocorrelation to prevent ratings inflation
        
        Formula: 2.05 / (WinnerEloDiff * 0.001 + 2.05)
        """
        return 2.05 / (winner_elo_diff * 0.001 + 2.05)
    
    def calculate_elo_shift(self, team_won, team_win_prob, margin, winner_elo_diff):
        """
        Calculate Elo rating change after a game
        
        shift = K * MOV_multiplier * Pregame_favorite_multiplier
        """
        # Margin of victory multiplier
        mov_mult = self.margin_of_victory_multiplier(margin)
        
        # Autocorrelation adjustment
        autocorr = self.autocorrelation_adjustment(winner_elo_diff)
        mov_mult *= autocorr
        
        # Pregame favorite multiplier (1 - win_prob if won, 0 - win_prob if lost)
        favorite_mult = team_won - team_win_prob
        
        # Total shift
        shift = self.k_factor * mov_mult * favorite_mult
        
        return shift
    
    def update_ratings(self, team_a, team_b, team_a_score, team_b_score, 
                      is_home_a, is_playoff):
        """
        Update Elo ratings for both teams after a game
        
        Returns: (team_a_pregame_elo, team_b_pregame_elo, team_a_win_prob, elo_shift)
        """
        # Get pregame ratings
        team_a_elo = self.get_rating(team_a)
        team_b_elo = self.get_rating(team_b)
        
        # Apply home ice advantage
        team_a_adj_elo = team_a_elo + (self.home_ice if is_home_a else 0)
        team_b_adj_elo = team_b_elo + (0 if is_home_a else self.home_ice)
        
        # Calculate win probability
        team_a_win_prob = self.calculate_win_probability(
            team_a_adj_elo, team_b_adj_elo, is_playoff
        )
        
        # Determine winner and margin
        team_a_won = 1 if team_a_score > team_b_score else 0
        margin = abs(team_a_score - team_b_score)
        
        # Calculate EloDiff for winner (for autocorrelation)
        if team_a_won:
            winner_elo_diff = team_a_adj_elo - team_b_adj_elo
        else:
            winner_elo_diff = team_b_adj_elo - team_a_adj_elo
        
        # Ensure winner_elo_diff is positive
        winner_elo_diff = abs(winner_elo_diff)
        
        # Calculate Elo shift
        elo_shift = self.calculate_elo_shift(
            team_a_won, team_a_win_prob, margin, winner_elo_diff
        )
        
        # Update ratings
        self.ratings[team_a] = team_a_elo + elo_shift
        self.ratings[team_b] = team_b_elo - elo_shift
        
        return team_a_elo, team_b_elo, team_a_win_prob, elo_shift
    
    def regress_ratings(self, season_end=False):
        """
        Regress all ratings toward league mean
        Used at end of season with 70% carryover
        """
        for team in self.ratings:
            current_rating = self.ratings[team]
            self.ratings[team] = (current_rating * self.carryover + 
                                 self.league_mean * (1 - self.carryover))


def transform_api_data_to_elo_format(df_api):
    """
    Transform API data format to the format expected by Elo calculation
    """
    rows = []
    
    for _, game in df_api.iterrows():
        rows.append({
            'game_id': game['game_id'],
            'date': game['start_date_utc'],
            'season': 20252026,  # Current season
            'home_team': game['home_abbrev'],
            'away_team': game['away_abbrev'],
            'home_score': game['home_score'],
            'away_score': game['away_score'],
            'is_playoff': game['game_type'] == 3,
            'period_descriptor': game.get('finish_type', 'REG')
        })
    
    return pd.DataFrame(rows)


def calculate_elo_for_current_season(df_current_games, elo_system):
    """
    Calculate Elo ratings for current season games using existing Elo system
    
    Parameters:
    - df_current_games: DataFrame of current season games
    - elo_system: NHLElo object with ratings loaded from end of last season
    
    Returns: DataFrame with Elo calculations for current season
    """
    results = []
    
    for idx, game in df_current_games.iterrows():
        # Update ratings and get game data
        home_pregame_elo, away_pregame_elo, home_win_prob, elo_shift = elo_system.update_ratings(
            team_a=game['home_team'],
            team_b=game['away_team'],
            team_a_score=game['home_score'],
            team_b_score=game['away_score'],
            is_home_a=True,
            is_playoff=game['is_playoff']
        )
        
        # Store results
        results.append({
            'game_id': game['game_id'],
            'date': game['date'],
            'season': game['season'],
            'home_team': game['home_team'],
            'away_team': game['away_team'],
            'home_score': game['home_score'],
            'away_score': game['away_score'],
            'home_pregame_elo': home_pregame_elo,
            'away_pregame_elo': away_pregame_elo,
            'home_postgame_elo': elo_system.get_rating(game['home_team']),
            'away_postgame_elo': elo_system.get_rating(game['away_team']),
            'home_win_prob': home_win_prob,
            'elo_shift': elo_shift,
            'is_playoff': game['is_playoff'],
            'period_descriptor': game['period_descriptor']
        })
    
    return pd.DataFrame(results)


def initialize_elo_from_dataframe(df, current_season=20252026):
    """
    Initialize Elo system with ratings from the latest NHL games in dataframe
    Filters to NHL teams only
    
    Parameters:
    - df: DataFrame with Elo ratings
    - current_season: The season we're initializing for
    
    Returns: NHLElo object with ratings loaded
    """
    elo_system = NHLElo()
    
    # Filter to NHL games only
    df_nhl = df[
        df['home_team'].isin(NHL_TEAMS) & 
        df['away_team'].isin(NHL_TEAMS)
    ].copy()
    
    # Get the most recent season in the data
    last_season = df_nhl['season'].max()
    
    # If we're loading for a new season, get last season's final ratings and regress
    if current_season > last_season:
        last_season_games = df_nhl[df_nhl['season'] == last_season]
        
        # Get the final Elo rating for each team
        team_final_elos = {}
        for team in pd.concat([last_season_games['home_team'], last_season_games['away_team']]).unique():
            home_games = last_season_games[last_season_games['home_team'] == team]
            away_games = last_season_games[last_season_games['away_team'] == team]
            
            if not home_games.empty:
                latest_home = home_games.iloc[-1]
                team_final_elos[team] = latest_home['home_postgame_elo']
            elif not away_games.empty:
                latest_away = away_games.iloc[-1]
                team_final_elos[team] = latest_away['away_postgame_elo']
        
        # Load ratings and apply regression
        for team, rating in team_final_elos.items():
            elo_system.set_rating(team, rating)
        
        elo_system.regress_ratings(season_end=True)
        print("Applied season regression to Elo ratings")
    
    # If same season, get latest ratings from most recent games
    else:
        current_season_games = df_nhl[df_nhl['season'] == current_season]
        
        # Get the max date and max game_id
        max_date, max_game_id = get_last_game_info(current_season_games)
        
        # Get all teams and their latest ratings
        for team in pd.concat([current_season_games['home_team'], current_season_games['away_team']]).unique():
            home_games = current_season_games[current_season_games['home_team'] == team]
            away_games = current_season_games[current_season_games['away_team'] == team]
            
            # Combine and sort by game_id to get the most recent game
            all_team_games = []
            
            if not home_games.empty:
                for _, game in home_games.iterrows():
                    all_team_games.append({
                        'game_id': game['game_id'],
                        'date': game['date'],
                        'postgame_elo': game['home_postgame_elo']
                    })
            
            if not away_games.empty:
                for _, game in away_games.iterrows():
                    all_team_games.append({
                        'game_id': game['game_id'],
                        'date': game['date'],
                        'postgame_elo': game['away_postgame_elo']
                    })
            
            if all_team_games:
                # Sort by game_id to get the most recent
                all_team_games = sorted(all_team_games, key=lambda x: x['game_id'], reverse=True)
                latest_elo = all_team_games[0]['postgame_elo']
                elo_system.set_rating(team, latest_elo)
    
    return elo_system


def process_historical_data(use_cache=True, save_cache=True):
    """
    Main function that efficiently processes historical data with caching
    Filters to NHL games only (excludes Olympics, international tournaments)
    
    Parameters:
    - use_cache: If True, loads cached data and only fetches new games
    - save_cache: If True, saves updated data to cache after processing
    
    Returns: Complete DataFrame with all historical + current season Elo ratings
    """
    
    # Try to load cached data
    if use_cache:
        df_cached = load_cached_data()
        
        if df_cached is not None:
            max_date, max_game_id = get_last_game_info(df_cached)
            print(f"Last NHL game in cache: {max_date} (game_id: {max_game_id})")
            
            # Pull only new games since last cached game
            df_new_games_api = pull_finished_games_since_date(max_date, max_game_id)
            
            if df_new_games_api.empty:
                print("No new games to process. Returning cached data.")
                return df_cached
            
            # Transform new games to Elo format
            df_new_games = transform_api_data_to_elo_format(df_new_games_api)
            
            # Sort by game_id to ensure chronological processing
            df_new_games = df_new_games.sort_values('game_id').reset_index(drop=True)
            
            # Initialize Elo system from cached data's latest ratings
            print("Initializing Elo from cached ratings...")
            elo_system = initialize_elo_from_dataframe(df_cached)
            
            # Calculate Elo for new games
            print(f"Calculating Elo for {len(df_new_games)} new games...")
            df_new_games_elo = calculate_elo_for_current_season(df_new_games, elo_system)
            
            # Concatenate with cached data
            df_complete = pd.concat([df_cached, df_new_games_elo], ignore_index=True)
            
            # Save updated cache
            if save_cache:
                save_cached_data(df_complete)
            
            print(f"Total games: {len(df_complete)}")
            print(f"Date range: {df_complete['date'].min()} to {df_complete['date'].max()}")
            return df_complete
    
    # If no cache or cache disabled, do full processing
    print("No cache found or cache disabled. Processing from scratch...")
    
    # Load original historic data
    df_historic = pull_historic_data()
    
    # Pull all current season data
    df_current_season_api = pull_finished_games_since_date()
    
    if df_current_season_api.empty:
        print("No current season games found, returning historic data only")
        if save_cache:
            save_cached_data(df_historic)
        return df_historic
    
    # Transform API data
    df_current_season = transform_api_data_to_elo_format(df_current_season_api)
    
    # Sort by game_id to ensure chronological processing
    df_current_season = df_current_season.sort_values('game_id').reset_index(drop=True)
    
    # Initialize Elo from end of last season
    elo_system = initialize_elo_from_dataframe(df_historic, current_season=20252026)
    
    # Calculate Elo for current season
    print(f"Calculating Elo for {len(df_current_season)} current season games...")
    df_current_season_elo = calculate_elo_for_current_season(df_current_season, elo_system)
    
    # Concatenate
    df_complete = pd.concat([df_historic, df_current_season_elo], ignore_index=True)
    
    # Save cache
    if save_cache:
        save_cached_data(df_complete)
    
    print(f"Complete dataset: {len(df_complete)} total games")
    print(f"Date range: {df_complete['date'].min()} to {df_complete['date'].max()}")
    
    return df_complete
