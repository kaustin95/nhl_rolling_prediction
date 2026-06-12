import pandas as pd
import requests
import numpy as np
from datetime import datetime, timedelta, timezone


def pull_historic_data():
    df = pd.read_parquet('../data/historic_data/historic_data_ending_june25.parquet')
    return df

def pull_finished_games_current_season():
    """
    Pull finished games from current season with scores
    """
    season = "20252026"
    season_start = datetime(2024, 10, 1, tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    
    games = []
    seen_game_ids = set()
    
    # Iterate through each week from season start to now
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
                    
                    dt = datetime.fromisoformat(g["startTimeUTC"].replace("Z", "+00:00"))
                    
                    # Only finished games up to now
                    if dt > now or g.get("gameState") not in ["OFF", "FINAL"]:
                        continue
                    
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
                    
                    # GET THE SCORES - this is what was missing!
                    home_score = g.get("homeTeam", {}).get("score", 0)
                    away_score = g.get("awayTeam", {}).get("score", 0)
                    
                    games.append({
                        "game_id": game_id,
                        "game_type": g.get("gameType"),
                        "venue": g.get("venue", {}).get("default"),
                        "start_date_utc": dt.date().isoformat(),
                        "start_time_utc": dt.time().strftime("%H:%M:%S"),
                        "home_id": g['homeTeam']['id'],
                        "home_abbrev": g["homeTeam"]["abbrev"],
                        "home_score": home_score,  # Added
                        "away_id": g['awayTeam']['id'],
                        "away_abbrev": g["awayTeam"]["abbrev"],
                        "away_score": away_score,  # Added
                        "finish_type": finish
                    })
        except Exception as e:
            print(f"Error fetching {current_date.date()}: {e}")
            pass
        
        # Move forward by 7 days (each API call returns a week)
        current_date += timedelta(days=7)
    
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
            'home_score': game['home_score'],  # Now using actual scores
            'away_score': game['away_score'],  # Now using actual scores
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


def process_historical_data():
    """
    Main function that:
    1. Pulls historic database (2013 to start of 2024-25 season) with Elo already calculated
    2. Pulls current season data
    3. Calculates Elos for current season
    4. Concatenates the two
    
    Returns: Complete DataFrame with all historical + current season Elo ratings
    """
    
    # Step 1: Pull historic data with Elo already calculated
    print("Loading historic data...")
    df_historic = pull_historic_data()
    
    # Step 2: Pull current season data from API
    print("Pulling current season data...")
    df_current_season_api = pull_finished_games_current_season()
    
    if df_current_season_api.empty:
        print("No current season games found, returning historic data only")
        return df_historic
    
    # Transform API data to match historic format
    df_current_season = transform_api_data_to_elo_format(df_current_season_api)
    
    # Step 3: Initialize Elo system with ratings from end of last season
    print("Initializing Elo system with end-of-season ratings...")
    elo_system = NHLElo()
    
    # Get the last game from historic data to extract final Elo ratings
    last_season_games = df_historic[df_historic['season'] == df_historic['season'].max()]
    
    # Get the final Elo rating for each team from historic data
    team_final_elos = {}
    for team in pd.concat([last_season_games['home_team'], last_season_games['away_team']]).unique():
        # Get the most recent game for this team
        home_games = last_season_games[last_season_games['home_team'] == team]
        away_games = last_season_games[last_season_games['away_team'] == team]
        
        if not home_games.empty:
            latest_home = home_games.iloc[-1]
            team_final_elos[team] = latest_home['home_postgame_elo']
        elif not away_games.empty:
            latest_away = away_games.iloc[-1]
            team_final_elos[team] = latest_away['away_postgame_elo']
    
    # Load final Elo ratings into the system and apply regression for new season
    for team, rating in team_final_elos.items():
        elo_system.set_rating(team, rating)
    
    # Apply season regression (70% carryover)
    elo_system.regress_ratings(season_end=True)
    
    # Step 4: Calculate Elo for current season games
    print(f"Calculating Elo for {len(df_current_season)} current season games...")
    df_current_season_elo = calculate_elo_for_current_season(df_current_season, elo_system)
    
    # Step 5: Concatenate historic and current season data
    print("Concatenating historic and current season data...")
    df_complete = pd.concat([df_historic, df_current_season_elo], ignore_index=True)
    
    print(f"Complete dataset: {len(df_complete)} total games")
    print(f"Date range: {df_complete['date'].min()} to {df_complete['date'].max()}")
    
    return df_complete


