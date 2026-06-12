# calculate_pregame_odds.py
"""
NHL Pre-Game Odds Calculator
Uses Elo ratings and bivariate Poisson to generate betting probabilities for scheduled games.

Simple usage:
    from calculate_pregame_odds import generate_pregame_probabilities
    enhanced_schedule, probabilities = generate_pregame_probabilities(schedule_df)
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
from scipy.stats import poisson
from scipy.optimize import minimize


# Get project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Configuration - matches pull_historic_cache.py structure
CACHE_PATH = PROJECT_ROOT / 'data' / 'historic_data' / 'nhl_historic_match_complete_data_cache.parquet'
CORRELATION_CACHE = PROJECT_ROOT / 'data' / 'historic_data' / 'bivariate_correlation.txt'
MASTER_JSON_PATH = PROJECT_ROOT / 'data' / 'forward_prediction' / 'master_nhl_pregame_probabilities.json'
MASTER_CSV_PATH = PROJECT_ROOT / 'data' / 'forward_prediction' / 'master_nhl_pregame_matchwinner.csv'

# Team abbreviation to name mapping
TEAM_ABBREV_TO_NAME = {
    'NJD': 'New Jersey Devils',
    'NYI': 'New York Islanders',
    'NYR': 'New York Rangers',
    'PHI': 'Philadelphia Flyers',
    'PIT': 'Pittsburgh Penguins',
    'BOS': 'Boston Bruins',
    'BUF': 'Buffalo Sabres',
    'MTL': 'Montreal Canadiens',
    'OTT': 'Ottawa Senators',
    'TOR': 'Toronto Maple Leafs',
    'CAR': 'Carolina Hurricanes',
    'FLA': 'Florida Panthers',
    'TBL': 'Tampa Bay Lightning',
    'WSH': 'Washington Capitals',
    'CHI': 'Chicago Blackhawks',
    'DET': 'Detroit Red Wings',
    'NSH': 'Nashville Predators',
    'STL': 'St Louis Blues',
    'CGY': 'Calgary Flames',
    'COL': 'Colorado Avalanche',
    'EDM': 'Edmonton Oilers',
    'VAN': 'Vancouver Canucks',
    'ANA': 'Anaheim Ducks',
    'DAL': 'Dallas Stars',
    'LAK': 'Los Angeles Kings',
    'SJS': 'San Jose Sharks',
    'CBJ': 'Columbus Blue Jackets',
    'MIN': 'Minnesota Wild',
    'WPG': 'Winnipeg Jets',
    'VGK': 'Vegas Golden Knights',
    'SEA': 'Seattle Kraken',
    'UTA': 'Utah Mammoth'
}

class NHLElo:
    def __init__(self, k_factor=6, home_ice_advantage=50, playoff_multiplier=1.25, 
                 carryover=0.7, league_mean=1505):
        """Initialize NHL Elo rating system based on 538 methodology"""
        self.k_factor = k_factor
        self.home_ice = home_ice_advantage
        self.playoff_mult = playoff_multiplier
        self.carryover = carryover
        self.league_mean = league_mean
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


class BivariatePoisson:
    """Bivariate Poisson model for correlated team scores"""
    
    def __init__(self, correlation=None):
        """
        Parameters:
        - correlation: If provided, use this value. If None, must call estimate_correlation()
        """
        self.correlation = correlation if correlation is not None else 0.0
        
    def estimate_correlation(self, historical_games_df):
        """Estimate correlation parameter from historical data using MLE"""
        
        def neg_log_likelihood(rho, home_goals, away_goals, lambda_home, lambda_away):
            total_ll = 0
            for h_goals, a_goals, lh, la in zip(home_goals, away_goals, lambda_home, lambda_away):
                prob = self.bivariate_poisson_prob(h_goals, a_goals, lh, la, rho)
                prob = max(prob, 1e-10)
                total_ll += np.log(prob)
            return -total_ll
        
        historical_games_df = historical_games_df.copy()
        historical_games_df['elo_diff'] = (
            historical_games_df['home_pregame_elo'] + 50 - historical_games_df['away_pregame_elo']
        )
        historical_games_df['lambda_home'] = 2.8411351 + (0.0042408 * historical_games_df['elo_diff'])
        historical_games_df['lambda_away'] = 2.8411351 + (0.0042408 * -historical_games_df['elo_diff'])
        
        result = minimize(
            neg_log_likelihood,
            x0=[0.0],
            args=(
                historical_games_df['home_score'].values,
                historical_games_df['away_score'].values,
                historical_games_df['lambda_home'].values,
                historical_games_df['lambda_away'].values
            ),
            method='L-BFGS-B',
            bounds=[(-0.5, 0.5)]
        )
        
        self.correlation = result.x[0]
        return self.correlation
    
    def bivariate_poisson_prob(self, home_goals, away_goals, lambda_home, lambda_away, rho):
        """Calculate probability of specific scoreline"""
        lambda_x = max(lambda_home - rho, 1e-10)
        lambda_y = max(lambda_away - rho, 1e-10)
        lambda_z = max(rho, 1e-10)
        
        total_prob = 0
        for z in range(min(home_goals, away_goals) + 1):
            prob_x = poisson.pmf(home_goals - z, lambda_x)
            prob_y = poisson.pmf(away_goals - z, lambda_y)
            prob_z = poisson.pmf(z, lambda_z)
            total_prob += prob_x * prob_y * prob_z
        
        return total_prob
    
    def sample_bivariate_poisson(self, lambda_home, lambda_away):
        """Sample from bivariate Poisson distribution"""
        lambda_x = max(lambda_home - self.correlation, 0.01)
        lambda_y = max(lambda_away - self.correlation, 0.01)
        lambda_z = max(self.correlation, 0)
        
        x = np.random.poisson(lambda_x)
        y = np.random.poisson(lambda_y)
        z = np.random.poisson(lambda_z)
        
        return x + z, y + z


class NHLGameSimulator:
    """Simulate NHL games using Elo + conditional bivariate Poisson"""
    
    def __init__(self, elo_system, bivariate_model):
        self.elo = elo_system
        self.bivariate = bivariate_model
    
    def calculate_overtime_probability(self, elo_diff):
        """Probability game goes to OT"""
        elo_diff = abs(elo_diff)
        exponent = -1 * (-1.1320032 + (-0.0009822 * elo_diff))
        return 1 / (1 + np.exp(exponent))
    
    def simulate_single_game(self, home_team, away_team, is_playoff=False, n_simulations=100000):
        """Simulate game using 538 method with bivariate Poisson"""
        
        home_elo = self.elo.get_rating(home_team)
        away_elo = self.elo.get_rating(away_team)
        
        home_adj_elo = home_elo + self.elo.home_ice
        away_adj_elo = away_elo
        elo_diff = home_adj_elo - away_adj_elo
        
        if is_playoff:
            elo_diff *= self.elo.playoff_mult
        
        home_win_prob = 1 / (10 ** (-elo_diff / 400) + 1)
        
        lambda_home = 2.8411351 + (0.0042408 * elo_diff)
        lambda_away = 2.8411351 + (0.0042408 * -elo_diff)
        
        results = {
            'home_wins': 0,
            'away_wins': 0,
            'ot_games': 0,
            'so_games': 0,
            'scorelines': {},
            'home_goals_total': 0,
            'away_goals_total': 0,
            'home_covers_puck_line': 0,
            'away_covers_puck_line': 0,
            'over_5_5': 0,
            'over_6_5': 0,
        }
        
        for _ in range(n_simulations):
            home_wins = np.random.random() < home_win_prob
            
            prob_ot = self.calculate_overtime_probability(abs(elo_diff))
            went_to_ot = np.random.random() < prob_ot
            went_to_so = False
            if went_to_ot:
                went_to_so = np.random.random() < 0.49
            
            valid = False
            attempts = 0
            while not valid and attempts < 1000:
                home_score, away_score = self.bivariate.sample_bivariate_poisson(
                    lambda_home, lambda_away
                )
                
                if home_wins:
                    correct_winner = (home_score > away_score)
                else:
                    correct_winner = (away_score > home_score)
                
                if went_to_ot or went_to_so:
                    correct_margin = (abs(home_score - away_score) == 1)
                else:
                    correct_margin = True
                
                if correct_winner and correct_margin:
                    valid = True
                
                attempts += 1
            
            if home_wins:
                results['home_wins'] += 1
            else:
                results['away_wins'] += 1
            
            if went_to_ot or went_to_so:
                results['ot_games'] += 1
            if went_to_so:
                results['so_games'] += 1
            
            scoreline = (home_score, away_score)
            results['scorelines'][scoreline] = results['scorelines'].get(scoreline, 0) + 1
            
            results['home_goals_total'] += home_score
            results['away_goals_total'] += away_score
            
            if home_score - away_score >= 2:
                results['home_covers_puck_line'] += 1
            if away_score - home_score >= 2:
                results['away_covers_puck_line'] += 1
            
            total_goals = home_score + away_score
            if total_goals > 5.5:
                results['over_5_5'] += 1
            if total_goals > 6.5:
                results['over_6_5'] += 1
        
        return {
            'home_team': home_team,
            'away_team': away_team,
            'home_elo': home_elo,
            'away_elo': away_elo,
            'elo_diff': elo_diff,
            'lambda_home': lambda_home,
            'lambda_away': lambda_away,
            'home_win_prob': results['home_wins'] / n_simulations,
            'away_win_prob': results['away_wins'] / n_simulations,
            'ot_prob': results['ot_games'] / n_simulations,
            'so_prob': results['so_games'] / n_simulations,
            'home_expected_goals': results['home_goals_total'] / n_simulations,
            'away_expected_goals': results['away_goals_total'] / n_simulations,
            'home_puck_line_prob': results['home_covers_puck_line'] / n_simulations,
            'away_puck_line_prob': results['away_covers_puck_line'] / n_simulations,
            'over_5_5_prob': results['over_5_5'] / n_simulations,
            'under_5_5_prob': 1 - (results['over_5_5'] / n_simulations),
            'over_6_5_prob': results['over_6_5'] / n_simulations,
            'under_6_5_prob': 1 - (results['over_6_5'] / n_simulations),
            'scorelines': {
                score: count / n_simulations 
                for score, count in results['scorelines'].items()
            }
        }


def _load_elo_from_cache():
    """Load latest Elo ratings from the cached parquet file"""
    
    if not CACHE_PATH.exists():
        raise FileNotFoundError(
            f"Cache file not found at {CACHE_PATH}\n"
            "Run pull_historic_cache.py to create the cache first."
        )
    
    print(f"Loading Elo ratings from {CACHE_PATH}...")
    
    # Load the cached data
    df = pd.read_parquet(CACHE_PATH)
    
    # Get the current season (or most recent season in data)
    current_season = df['season'].max()
    current_season_games = df[df['season'] == current_season]
    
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
    
    # Create Elo system and load ratings
    elo_system = NHLElo()
    for team, rating in team_elos.items():
        elo_system.ratings[team] = rating
    
    #print(f"  Loaded {len(elo_system.ratings)} team ratings")
    return elo_system


def _load_or_estimate_correlation():
    """Load correlation from cache or estimate from historical data"""
    
    # Try to load from cache
    if CORRELATION_CACHE.exists():
        print(f"Loading correlation from {CORRELATION_CACHE}...")
        with open(CORRELATION_CACHE, 'r') as f:
            correlation = float(f.read().strip())
        return correlation
    
    else:
        
        if not CACHE_PATH.exists():
            raise FileNotFoundError(
                f"Historical data cache not found at {CACHE_PATH}\n"
                "Cannot estimate correlation without historical data."
            )
        
        # Load historical data
        df = pd.read_parquet(CACHE_PATH)
        
        # Use recent seasons for correlation (2022-2023 onward)
        recent_games = df[df['season'] >= 20222023].copy()
        
        bivariate = BivariatePoisson()
        correlation = bivariate.estimate_correlation(recent_games)
        
        # Save to cache
        CORRELATION_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with open(CORRELATION_CACHE, 'w') as f:
            f.write(str(correlation))
        
        
        return correlation


def generate_pregame_probabilities(schedule_df):
    """
    Generate pre-game probabilities for a schedule of games
    
    This is the ONLY function you need to call!
    
    Parameters:
    -----------
    schedule_df : DataFrame
        Schedule from pull_schedule.get_schedule_with_elo()
        Required columns: game_id, home_abbrev, away_abbrev, venue, start_time_utc,
                         home_elo_pre, away_elo_pre
    
    Returns:
    --------
    enhanced_schedule_df : DataFrame
        Schedule with added probability columns
    probabilities_dict : dict
        Complete probabilities for all games
        
    Files Created:
    --------------
    - nhl_pregame_probabilities_YYYYMMDD.json (daily full probability data)
    - nhl_pregame_matchwinner_YYYYMMDD.csv (daily match winner probabilities)
    - master_nhl_pregame_probabilities.json (cumulative full probability data)
    - master_nhl_pregame_matchwinner.csv (cumulative match winner probabilities)
    """
    
    if schedule_df.empty:
        print("No games in schedule. Skipping probability generation.")
        return schedule_df, {}
    
    # Verify required columns
    required_cols = ['game_id', 'home_abbrev', 'away_abbrev', 'home_elo_pre', 'away_elo_pre']
    missing_cols = [col for col in required_cols if col not in schedule_df.columns]
    if missing_cols:
        raise ValueError(
            f"Schedule missing required columns: {missing_cols}\n"
            "Use pull_schedule.get_schedule_with_elo() to get properly formatted schedule."
        )
    
    # Load Elo system (for the simulator - uses cached ratings structure)
    elo_system = _load_elo_from_cache()
    
    # Load/estimate correlation
    correlation = _load_or_estimate_correlation()
    bivariate_model = BivariatePoisson(correlation=correlation)
    
    # Generate filenames with current date
    current_date = datetime.now().strftime('%Y%m%d')
    json_path = PROJECT_ROOT / 'data' / 'forward_prediction' / f'nhl_pregame_probabilities_{current_date}.json'
    csv_path = PROJECT_ROOT / 'data' / 'forward_prediction' / f'nhl_pregame_matchwinner_{current_date}.csv'
    
    # Initialize simulator
    simulator = NHLGameSimulator(elo_system, bivariate_model)
    
    # Storage
    enhanced_rows = []
    all_probabilities = {}
    consistency_failures = []
    
    print(f"\nGenerating probabilities for {len(schedule_df)} games (100,000 simulations each)...")
    
    for idx, game in tqdm(schedule_df.iterrows(), total=len(schedule_df), desc="Simulating"):
        
        # Run simulation
        sim_results = simulator.simulate_single_game(
            game['home_abbrev'],
            game['away_abbrev'],
            is_playoff=False,
            n_simulations=100000
        )
        
        # Quick consistency check
        elo_diff = (game['home_elo_pre'] + 50) - game['away_elo_pre']
        elo_analytical = 1 / (10 ** (-elo_diff / 400) + 1)
        
        if abs(sim_results['home_win_prob'] - elo_analytical) > 0.02:
            consistency_failures.append({
                'game_id': game['game_id'],
                'matchup': f"{game['home_abbrev']} vs {game['away_abbrev']}",
                'difference': abs(sim_results['home_win_prob'] - elo_analytical)
            })
        
        # Enhanced schedule row
        enhanced_row = game.to_dict()
        enhanced_row['home_name'] = TEAM_ABBREV_TO_NAME.get(game['home_abbrev'], game['home_abbrev'])
        enhanced_row['away_name'] = TEAM_ABBREV_TO_NAME.get(game['away_abbrev'], game['away_abbrev'])
        enhanced_row['home_win_prob'] = sim_results['home_win_prob']
        enhanced_row['away_win_prob'] = sim_results['away_win_prob']
        enhanced_row['home_expected_goals'] = sim_results['home_expected_goals']
        enhanced_row['away_expected_goals'] = sim_results['away_expected_goals']
        enhanced_row['prediction_timestamp'] = datetime.now().isoformat()
        enhanced_rows.append(enhanced_row)
        
        # Calculate complementary probabilities
        home_plus_1_5_prob = 1 - sim_results['away_puck_line_prob']
        away_plus_1_5_prob = 1 - sim_results['home_puck_line_prob']
        
        game_probs = {
            'game_info': {
                'game_id': str(game['game_id']),
                'home_team': game['home_abbrev'],
                'home_name': TEAM_ABBREV_TO_NAME.get(game['home_abbrev'], game['home_abbrev']),
                'away_team': game['away_abbrev'],
                'away_name': TEAM_ABBREV_TO_NAME.get(game['away_abbrev'], game['away_abbrev']),
                'venue': game.get('venue', 'Unknown'),
                'start_time_utc': str(game.get('start_time_utc', '')),
                'home_elo': float(game['home_elo_pre']),
                'away_elo': float(game['away_elo_pre']),
                'expected_goals_home': float(sim_results['home_expected_goals']),
                'expected_goals_away': float(sim_results['away_expected_goals']),
                'prediction_timestamp': datetime.now().isoformat()
            },
            
            'moneyline': {
                'home_win': float(sim_results['home_win_prob']),
                'away_win': float(sim_results['away_win_prob'])
            },
            
            'puckline': {
                'home_-1.5': float(sim_results['home_puck_line_prob']),
                'home_+1.5': float(home_plus_1_5_prob),
                'away_-1.5': float(sim_results['away_puck_line_prob']),
                'away_+1.5': float(away_plus_1_5_prob)
            },
            
            'totals': {
                'over_5.5': float(sim_results['over_5_5_prob']),
                'under_5.5': float(sim_results['under_5_5_prob']),
                'over_6.5': float(sim_results['over_6_5_prob']),
                'under_6.5': float(sim_results['under_6_5_prob'])
            },
            
            'game_flow': {
                'regulation': float(1 - sim_results['ot_prob']),
                'overtime': float(sim_results['ot_prob'] - sim_results['so_prob']),
                'shootout': float(sim_results['so_prob'])
            },
            
            'correct_scores': {}
        }
        
        # Add correct scores (top 15 most likely)
        sorted_scores = sorted(
            sim_results['scorelines'].items(),
            key=lambda x: x[1],
            reverse=True
        )[:15]
        
        for (h, a), prob in sorted_scores:
            if prob > 0.005:
                game_probs['correct_scores'][f'{h}-{a}'] = float(prob)
        
        all_probabilities[str(game['game_id'])] = game_probs
    
    # Create enhanced DataFrame
    enhanced_schedule_df = pd.DataFrame(enhanced_rows)
    
    # Save JSON
    with open(json_path, 'w') as f:
        json.dump(all_probabilities, f, indent=2)
    
    # Save CSV (match winner only)
    csv_columns = ['game_id', 'home_abbrev', 'home_name', 'away_abbrev', 'away_name', 
                   'home_elo_pre', 'away_elo_pre',
                   'home_win_prob', 'away_win_prob', 'home_expected_goals', 'away_expected_goals',
                   'prediction_timestamp']
    
    # Include optional columns if they exist
    optional_columns = ['venue', 'start_time_utc', 'start_date_utc']
    for col in optional_columns:
        if col in enhanced_schedule_df.columns:
            csv_columns.insert(csv_columns.index('home_elo_pre'), col)
    
    matchwinner_df = enhanced_schedule_df[csv_columns].copy()
    matchwinner_df.to_csv(csv_path, index=False, mode='w')
    
    # Print summary
    print(f"\n Generated probabilities for {len(schedule_df)} games")
    print(f"💾 JSON saved to: {json_path}")
    print(f"💾 CSV saved to: {csv_path}")
    
    if consistency_failures:
        print(f"\n {len(consistency_failures)} games with >2% Monte Carlo noise")
    else:
        print(f"\n All games passed consistency check")

      # Handle master JSON
    master_json_data = {}
    if MASTER_JSON_PATH.exists():
        print(f"\nLoading existing master JSON from {MASTER_JSON_PATH}...")
        with open(MASTER_JSON_PATH, 'r') as f:
            master_json_data = json.load(f)
        print(f"  Found {len(master_json_data)} existing predictions")
    
    # Update master JSON with new predictions (overwrites duplicates)
    master_json_data.update(all_probabilities)
    
    # Save updated master JSON
    MASTER_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MASTER_JSON_PATH, 'w') as f:
        json.dump(master_json_data, f, indent=2)
    print(f" Master JSON updated: {MASTER_JSON_PATH} ({len(master_json_data)} total predictions)")
    
    # Handle master CSV
    if MASTER_CSV_PATH.exists():
        print(f"\nLoading existing master CSV from {MASTER_CSV_PATH}...")
        master_csv_df = pd.read_csv(MASTER_CSV_PATH)
        print(f"  Found {len(master_csv_df)} existing predictions")
        
        # Combine old and new data
        combined_df = pd.concat([master_csv_df, matchwinner_df], ignore_index=True)
        
        # Sort by prediction_timestamp (newest first) and drop duplicates keeping first (newest)
        # Sort by prediction_timestamp (newest first) and drop duplicates keeping first (newest)
        combined_df['prediction_timestamp'] = pd.to_datetime(combined_df['prediction_timestamp'], format='ISO8601', errors='coerce')
        combined_df = combined_df.sort_values('prediction_timestamp', ascending=False)
        combined_df = combined_df.drop_duplicates(subset=['game_id'], keep='first')
        
        # Sort by game_id for cleaner file
        combined_df = combined_df.sort_values('game_id')
        
    else:
        print(f"\nCreating new master CSV at {MASTER_CSV_PATH}...")
        combined_df = matchwinner_df.copy()
    
    # Save updated master CSV
    MASTER_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(MASTER_CSV_PATH, index=False)
    print(f" Master CSV updated: {MASTER_CSV_PATH} ({len(combined_df)} total predictions)")
    
    return enhanced_schedule_df, all_probabilities


if __name__ == "__main__":
    print("This module should be imported, not run directly.")
    print("\nSimple usage:")
    print("  from pull_schedule import get_schedule_with_elo")
    print("  from calculate_pregame_odds import generate_pregame_probabilities")
    print("  ")
    print("  schedule = get_schedule_with_elo()")
    print("  enhanced_schedule, probabilities = generate_pregame_probabilities(schedule)")

