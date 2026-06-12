# run_season_forecast.py
"""
Master script to run complete season forecast
"""

from forward_prediction.scripts.pull_historic_match_level_cache import process_historical_data
from scripts.pull_historic_match_level_cache import get_remaining_schedule, get_current_standings_from_api
from scripts.simulate_season import run_season_forecast


def main():
    """
    Complete pipeline to generate season forecast
    """
    
    print("="*70)
    print("NHL SEASON FORECAST PIPELINE")
    print("="*70)
    
    # Step 1: Ensure historical data cache is up to date
    print("\nStep 1: Updating historical data cache...")
    process_historical_data(use_cache=True, save_cache=True)
    
    # Step 2: Fetch remaining schedule
    print("\nStep 2: Fetching remaining schedule...")
    remaining = get_remaining_schedule(include_playoffs=False)
    
    if remaining.empty:
        print("❌ No remaining games found. Season may be over.")
        return None
    
    print(f"✅ Found {len(remaining)} remaining games")
    
    # Step 3: Get current standings
    print("\nStep 3: Fetching current standings...")
    standings = get_current_standings_from_api()
    
    if not standings:
        print("❌ Could not fetch standings")
        return None
    
    print(f"✅ Loaded standings for {len(standings)} teams")
    
    # Step 4: Run season simulations
    print("\nStep 4: Running season forecast...")
    print("⏱️  This will take several minutes (10,000 simulations)...")
    
    forecast = run_season_forecast(n_simulations=10000)
    
    return forecast


if __name__ == "__main__":
    forecast = main()
    
    if forecast:
        print("\n" + "="*70)
        print("✅ FORECAST COMPLETE")
        print("="*70)
        print("\nFiles created:")
        print("  - nhl_season_forecast_YYYYMMDD.json (full forecast)")
        print("\nUse this data to:")
        print("  - Track playoff races")
        print("  - Identify value bets on futures markets")
        print("  - Project division/conference winners")