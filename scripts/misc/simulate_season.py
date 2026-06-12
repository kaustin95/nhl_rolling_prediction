# simulate_season.py
"""
NHL Season Simulator - Full Season Monte Carlo Simulation
Simulates remaining regular season games and playoffs to calculate:
- Playoff probabilities
- Division/Conference standings probabilities
- Stanley Cup probabilities

Based on FiveThirtyEight's methodology with "hot" Elo ratings.
"""

import pandas as pd
import numpy as np
import json
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
from scipy.stats import poisson
from collections import defaultdict

# Import from existing modules
from scripts.calculate_pregame_odds import (
    BivariatePoisson, 
    NHLElo,
    _load_elo_from_cache,
    _load_or_estimate_correlation
)


from scripts.fetch_full_season_schedule import (
    get_remaining_schedule as fetch_remaining_games,
    get_current_standings as fetch_current_standings
)


# Configuration
CACHE_PATH = Path('../data/historic_data/complete_data_cache.parquet')

# Keep the get_remaining_schedule() as is
def get_remaining_schedule():
    """
    Get remaining games in the season
    Uses the schedule fetcher we built
    """
    print("Fetching remaining schedule...")
    remaining = fetch_remaining_games(include_playoffs=False)
    
    # Ensure column names match what simulator expects
    if not remaining.empty:
        # Rename columns to match simulator expectations
        remaining = remaining.rename(columns={
            'home_team': 'home_team',
            'away_team': 'away_team',
            'is_playoff': 'is_playoff'
        })
        
        # Ensure we have the required columns
        if 'is_playoff' not in remaining.columns:
            remaining['is_playoff'] = False
    
    return remaining


def get_current_standings():
    """
    Get current points for each team
    Uses API with fallback to cache
    """
    print("Fetching current standings...")
    return fetch_current_standings(season='20252026', use_cache_fallback=True)


def get_current_standings_from_cache():
    """
    Fallback: Get current standings from cache
    (Original implementation - kept as backup)
    """
    if not CACHE_PATH.exists():
        raise FileNotFoundError(f"Cache not found: {CACHE_PATH}")
    
    print("Loading current standings from cache...")
    df = pd.read_parquet(CACHE_PATH)
    



class NHLSeasonSimulator:
    """
    Simulate remainder of NHL season using hot Elo ratings
    """
    
    def __init__(self, elo_system, bivariate_model):
        self.base_elo_system = elo_system  # Base ratings (don't modify)
        self.bivariate = bivariate_model
        
        # NHL playoff structure
        self.teams_per_division = 8  # Approximate
        self.wildcard_spots = 2
        
    def simulate_game(self, home_team, away_team, elo_system, is_playoff=False):
        """
        Simulate a single game using current Elo ratings
        Returns: (home_score, away_score, home_won, went_to_ot, went_to_so)
        """
        # Get current Elo ratings from THIS simulation's Elo system
        home_elo = elo_system.get_rating(home_team)
        away_elo = elo_system.get_rating(away_team)
        
        # Apply home ice and playoff adjustments
        home_adj_elo = home_elo + elo_system.home_ice
        away_adj_elo = away_elo
        elo_diff = home_adj_elo - away_adj_elo
        
        if is_playoff:
            elo_diff *= elo_system.playoff_mult
        
        # Calculate win probability
        home_win_prob = 1 / (10 ** (-elo_diff / 400) + 1)
        
        # Determine winner
        home_wins = np.random.random() < home_win_prob
        
        # Determine if OT
        prob_ot = self._calculate_ot_probability(abs(elo_diff))
        went_to_ot = np.random.random() < prob_ot
        
        # Determine if shootout
        went_to_so = False
        if went_to_ot:
            went_to_so = np.random.random() < 0.49
        
        # Generate score
        lambda_home = 2.8411351 + (0.0042408 * elo_diff)
        lambda_away = 2.8411351 + (0.0042408 * -elo_diff)
        
        home_score, away_score = self._generate_valid_score(
            lambda_home, lambda_away, home_wins, went_to_ot, went_to_so
        )
        
        return home_score, away_score, home_wins, went_to_ot, went_to_so
    
    def _calculate_ot_probability(self, elo_diff):
        """Calculate probability game goes to OT"""
        elo_diff = abs(elo_diff)
        exponent = -1 * (-1.1320032 + (-0.0009822 * elo_diff))
        return 1 / (1 + np.exp(exponent))
    
    def _generate_valid_score(self, lambda_home, lambda_away, home_wins, 
                              went_to_ot, went_to_so, max_attempts=1000):
        """Generate a valid score using bivariate Poisson"""
        
        for _ in range(max_attempts):
            # Sample from bivariate Poisson
            home_score, away_score = self.bivariate.sample_bivariate_poisson(
                lambda_home, lambda_away
            )
            
            # Validate winner
            if home_wins:
                correct_winner = (home_score > away_score)
            else:
                correct_winner = (away_score > home_score)
            
            # Validate margin for OT/SO
            if went_to_ot or went_to_so:
                correct_margin = (abs(home_score - away_score) == 1)
            else:
                correct_margin = True
            
            if correct_winner and correct_margin:
                return home_score, away_score
        
        # Fallback if validation fails
        if home_wins:
            return (3, 2) if went_to_ot else (4, 2)
        else:
            return (2, 3) if went_to_ot else (2, 4)
    
    def calculate_points(self, home_score, away_score, went_to_ot, went_to_so):
        """
        Calculate points awarded using NHL system
        - Win (REG): 2 points
        - Win (OT/SO): 2 points
        - Loss (OT/SO): 1 point (loser point)
        - Loss (REG): 0 points
        
        Returns: (home_points, away_points)
        """
        if home_score > away_score:
            # Home wins
            home_points = 2
            away_points = 1 if (went_to_ot or went_to_so) else 0
        else:
            # Away wins
            away_points = 2
            home_points = 1 if (went_to_ot or went_to_so) else 0
        
        return home_points, away_points
    
    def simulate_single_season(self, remaining_schedule, current_standings):
        """
        Simulate one complete season
        
        Parameters:
        -----------
        remaining_schedule : DataFrame
            Games yet to be played (home_team, away_team, is_playoff)
        current_standings : dict
            Current points for each team {team: points}
        
        Returns:
        --------
        season_results : dict
            Final standings, playoff teams, etc.
        """
        # Create a copy of Elo system for this simulation (hot ratings)
        sim_elo = NHLElo()
        sim_elo.ratings = self.base_elo_system.ratings.copy()
        
        # Copy current standings
        standings = current_standings.copy()
        
        # Simulate each remaining game
        for _, game in remaining_schedule.iterrows():
            home_team = game['home_team']
            away_team = game['away_team']
            is_playoff = game.get('is_playoff', False)
            
            # Simulate game
            home_score, away_score, home_wins, went_to_ot, went_to_so = self.simulate_game(
                home_team, away_team, sim_elo, is_playoff
            )
            
            # Award points
            home_points, away_points = self.calculate_points(
                home_score, away_score, went_to_ot, went_to_so
            )
            
            standings[home_team] = standings.get(home_team, 0) + home_points
            standings[away_team] = standings.get(away_team, 0) + away_points
            
            # Update Elo ratings (hot simulation)
            sim_elo.update_ratings(
                home_team, away_team,
                home_score, away_score,
                is_home_a=True,
                is_playoff=is_playoff
            )
        
        # Determine playoff teams
        playoff_teams = self._determine_playoff_teams(standings)
        
        return {
            'standings': standings,
            'playoff_teams': playoff_teams,
            'final_elo': sim_elo.ratings.copy()
        }
    
    def _determine_playoff_teams(self, standings):
        """
        Determine which teams make playoffs based on points
        Simplified: Top 16 teams by points
        
        In reality, NHL uses divisional standings + wildcards
        """
        # Sort teams by points
        sorted_teams = sorted(standings.items(), key=lambda x: x[1], reverse=True)
        
        # Top 16 teams make playoffs
        playoff_teams = [team for team, points in sorted_teams[:16]]
        
        return playoff_teams
    
    def run_season_simulations(self, remaining_schedule, current_standings, n_simulations=10000):
        """
        Run full season simulation N times
        
        Returns: Season forecast with playoff probabilities
        """
        # Storage for results
        playoff_appearances = defaultdict(int)
        cup_wins = defaultdict(int)  # Would need playoff bracket simulation
        final_standings_distribution = defaultdict(lambda: defaultdict(int))
        
        print(f"\nRunning {n_simulations} season simulations...")
        print(f"Simulating {len(remaining_schedule)} remaining games per season")
        
        for sim in tqdm(range(n_simulations), desc="Simulating seasons"):
            # Run one season
            results = self.simulate_single_season(remaining_schedule, current_standings)
            
            # Record playoff appearances
            for team in results['playoff_teams']:
                playoff_appearances[team] += 1
            
            # Record final points for each team
            for team, points in results['standings'].items():
                final_standings_distribution[team][points] += 1
        
        # Calculate probabilities
        forecast = {}
        for team in current_standings.keys():
            forecast[team] = {
                'current_points': current_standings[team],
                'playoff_probability': playoff_appearances[team] / n_simulations,
                'projected_points': self._calculate_projected_points(
                    final_standings_distribution[team], n_simulations
                ),
                'points_distribution': dict(final_standings_distribution[team])
            }
        
        return forecast
    
    def _calculate_projected_points(self, points_distribution, n_simulations):
        """Calculate mean and percentiles of final points"""
        total_points = sum(points * count for points, count in points_distribution.items())
        mean_points = total_points / n_simulations
        
        # Calculate percentiles
        sorted_points = sorted(points_distribution.items())
        cumulative = 0
        p10, p50, p90 = None, None, None
        
        for points, count in sorted_points:
            cumulative += count
            percentile = cumulative / n_simulations
            
            if p10 is None and percentile >= 0.10:
                p10 = points
            if p50 is None and percentile >= 0.50:
                p50 = points
            if p90 is None and percentile >= 0.90:
                p90 = points
        
        return {
            'mean': round(mean_points, 1),
            'median': p50,
            'p10': p10,
            'p90': p90
        }




def get_current_standings():
    """
    Get current points for each team
    
    In a real implementation, this would:
    1. Fetch current NHL standings from API
    2. Extract points for each team
    3. Return as dict
    
    For now, pulls from cache (last known state)
    """
    if not CACHE_PATH.exists():
        raise FileNotFoundError(f"Cache not found: {CACHE_PATH}")
    
    print("Loading current standings from cache...")
    df = pd.read_parquet(CACHE_PATH)
    
    # Get current season
    current_season = df['season'].max()
    current_games = df[df['season'] == current_season]
    
    # Calculate points for each team
    standings = {}
    
    # Get all teams
    all_teams = pd.concat([
        current_games['home_team'],
        current_games['away_team']
    ]).unique()
    
    for team in all_teams:
        # Get all games for this team
        home_games = current_games[current_games['home_team'] == team]
        away_games = current_games[current_games['away_team'] == team]
        
        points = 0
        
        # Calculate points from home games
        for _, game in home_games.iterrows():
            home_score = game['home_score']
            away_score = game['away_score']
            went_to_ot = game['period_descriptor'] in ['OT', 'SO']
            
            if home_score > away_score:
                points += 2
            elif went_to_ot:
                points += 1
        
        # Calculate points from away games
        for _, game in away_games.iterrows():
            home_score = game['home_score']
            away_score = game['away_score']
            went_to_ot = game['period_descriptor'] in ['OT', 'SO']
            
            if away_score > home_score:
                points += 2
            elif went_to_ot:
                points += 1
        
        standings[team] = points
    
    print(f"Loaded standings for {len(standings)} teams")
    return standings


def run_season_forecast(n_simulations=10000):
    """
    Main function to run full season forecast
    
    Usage:
        from scripts.simulate_season import run_season_forecast
        forecast = run_season_forecast(n_simulations=10000)
    """
    
    # Load Elo system
    print("Loading Elo system...")
    elo_system = _load_elo_from_cache()
    
    # Load correlation
    print("Loading bivariate correlation...")
    correlation = _load_or_estimate_correlation()
    bivariate_model = BivariatePoisson(correlation=correlation)
    
    # Get current standings
    current_standings = get_current_standings()
    
    # Get remaining schedule
    remaining_schedule = get_remaining_schedule()
    
    if remaining_schedule.empty:
        print("\n❌ No remaining schedule available")
        return None
    
    print(f"\n✅ Ready to simulate:")
    print(f"   Teams: {len(current_standings)}")
    print(f"   Remaining games: {len(remaining_schedule)}")
    print(f"   Simulations: {n_simulations:,}")

    # Initialize simulator
    simulator = NHLSeasonSimulator(elo_system, bivariate_model)
    
    # Run simulations
    forecast = simulator.run_season_simulations(
        remaining_schedule,
        current_standings,
        n_simulations=n_simulations
    )
    
    # Save results
    current_date = datetime.now().strftime('%Y%m%d')
    output_path = f'../data/season_forecasts/nhl_season_forecast_{current_date}.json'
    
    with open(output_path, 'w') as f:
        json.dump(forecast, f, indent=2)
    
    print(f"\n✅ Season forecast saved to: {output_path}")
    
    # Print summary
    print("\n" + "="*70)
    print("PLAYOFF PROBABILITY FORECAST")
    print("="*70)
    
    # Sort teams by playoff probability
    sorted_teams = sorted(
        forecast.items(),
        key=lambda x: x[1]['playoff_probability'],
        reverse=True
    )
    
    print(f"\n{'Team':<10} {'Current Pts':<12} {'Playoff %':<12} {'Projected Pts':<15}")
    print("-" * 70)
    
    for team, data in sorted_teams:
        print(
            f"{team:<10} "
            f"{data['current_points']:<12} "
            f"{data['playoff_probability']:.1%}{'':>8} "
            f"{data['projected_points']['mean']:.1f} "
            f"({data['projected_points']['p10']}-{data['projected_points']['p90']})"
        )
    
    return forecast


if __name__ == "__main__":
    print("NHL Season Simulator")
    print("="*70)
    print("\nThis module simulates the remainder of the NHL season")
    print("to calculate playoff probabilities for each team.")
    print("\n⚠️  IMPORTANT: You need to implement get_remaining_schedule()")
    print("   This should fetch all remaining games from the NHL API")
    print("\nUsage:")
    print("  from scripts.simulate_season import run_season_forecast")
    print("  forecast = run_season_forecast(n_simulations=10000)")