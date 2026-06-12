"""
Add actual game results to master predictions CSV
Compares game_ids in master predictions with historical cache to add actual outcomes
"""

import pandas as pd
import numpy as np
from pathlib import Path


# Get project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Configuration
MASTER_CSV_PATH = PROJECT_ROOT / 'data' / 'forward_prediction' / 'master_nhl_pregame_matchwinner.csv'
HISTORIC_CACHE_PATH = PROJECT_ROOT / 'data' / 'historic_data' / 'nhl_historic_match_complete_data_cache.parquet'

# NHL Teams (32 teams as of 2025-26 season)
NHL_TEAMS = {
    'ANA', 'BOS', 'BUF', 'CAR', 'CBJ', 'CGY', 'CHI', 'COL',
    'DAL', 'DET', 'EDM', 'FLA', 'LAK', 'MIN', 'MTL', 'NJD',
    'NSH', 'NYI', 'NYR', 'OTT', 'PHI', 'PIT', 'SEA', 'SJS',
    'STL', 'TBL', 'TOR', 'UTA', 'VAN', 'VGK', 'WPG', 'WSH'
}


def add_game_winner_to_master():
    """
    Add actual game results to master predictions CSV
    No inputs, no outputs - just loads and saves files
    """
    
    # Load master predictions
    if not MASTER_CSV_PATH.exists():
        print(f" Master CSV not found at {MASTER_CSV_PATH}")
        print(" Run generate_pregame_probabilities first")
        return
    
    print(f"\nLoading master predictions from {MASTER_CSV_PATH}...")
    master_csv = pd.read_csv(MASTER_CSV_PATH)
    
    # Load historical data
    if not HISTORIC_CACHE_PATH.exists():
        print(f"Historic cache not found at {HISTORIC_CACHE_PATH}")
        return
    
    print(f"Loading historic results from {HISTORIC_CACHE_PATH}...")
    historic_df = pd.read_parquet(HISTORIC_CACHE_PATH)
    
    # Filter to NHL games only (exclude Olympics, international tournaments, etc.)
    print(f"Filtering NHL games only...")
    total_games = len(historic_df)
    historic_df = historic_df[
        historic_df['home_team'].isin(NHL_TEAMS) & 
        historic_df['away_team'].isin(NHL_TEAMS)
    ].copy()
    filtered_count = total_games - len(historic_df)
    print(f"  Kept {len(historic_df)} NHL games (filtered out {filtered_count} non-NHL games)")
    
    # Add result columns if they don't exist
    result_columns = ['home_team_win', 'home_team_score', 'away_team_score', 'correct_prediction']
    for col in result_columns:
        if col not in master_csv.columns:
            master_csv[col] = None
    
    # Create a lookup dictionary from historic data
    historic_lookup = {}
    for _, row in historic_df.iterrows():
        game_id = row['game_id']
        historic_lookup[game_id] = {
            'home_score': row['home_score'],
            'away_score': row['away_score'],
            'home_win': 1 if row['home_score'] > row['away_score'] else 0
        }
    
    # Match predictions with results
    matches_found = 0
    
    for idx, row in master_csv.iterrows():
        game_id = row['game_id']
        
        if game_id in historic_lookup:
            result = historic_lookup[game_id]
            master_csv.at[idx, 'home_team_win'] = result['home_win']
            master_csv.at[idx, 'home_team_score'] = result['home_score']
            master_csv.at[idx, 'away_team_score'] = result['away_score']
            
            # Check if prediction was correct
            # Prediction = whichever team has higher win probability
            predicted_home_win = row['home_win_prob'] > row['away_win_prob']
            actual_home_win = result['home_win'] == 1
            master_csv.at[idx, 'correct_prediction'] = 1 if predicted_home_win == actual_home_win else 0
            
            matches_found += 1
    
    # Save updated master CSV
    try:
        master_csv.to_csv(MASTER_CSV_PATH, index=False)
        print(f" Master CSV updated with results: {MASTER_CSV_PATH}")
        print(f"  Added results for {matches_found} games")
    except PermissionError:
        print(f"\n WARNING: Could not update master CSV (file is open)")
        print(f"   Please close {MASTER_CSV_PATH} and run again\n")
    
    # Calculate accuracy and Brier score for completed games
    completed_games = master_csv[master_csv['home_team_win'].notna()].copy()
    
    if len(completed_games) > 0:
        print(f"\n Model Performance (Match Winner):")
        print(f" Games with results: {len(completed_games)}")
        
        # Accuracy
        accuracy = completed_games['correct_prediction'].mean()
        print(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Brier Score
        # Brier = mean((predicted_prob - actual_outcome)^2)
        brier_scores = []
        for _, row in completed_games.iterrows():
            predicted_prob = row['home_win_prob']
            actual_outcome = row['home_team_win']
            brier_scores.append((predicted_prob - actual_outcome) ** 2)
        
        brier_score = np.mean(brier_scores)
        print(f"   Brier Score: {brier_score:.4f} (lower is better, 0 = perfect)")
        
    else:
        print(f"\n No completed games yet to calculate performance metrics")
    
    print(f"\n✅ Game results integration complete!")


if __name__ == "__main__":
    add_game_winner_to_master()
