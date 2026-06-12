from scripts.pull_historic_match_level_cache import process_historical_data
from scripts.pull_schedule import get_schedule_with_elo
from scripts.calculate_pregame_odds import generate_pregame_probabilities
from scripts.pull_odds_api import pull_and_add_game_odds
from scripts.add_game_winner_to_master import add_game_winner_to_master

def run_predictions():
    ''' pulls historic data, updates if there are new games since the max date in the database,
      and generates pregame probabilities for games in the next two days '''

    df_cache_2 = process_historical_data(use_cache=True, save_cache=True)
    schedule = get_schedule_with_elo()
    schedule_df, all_probabilities = generate_pregame_probabilities(schedule)
    pull_and_add_game_odds()  # Adds odds to both daily and master CSVs
    add_game_winner_to_master()

    return schedule_df, all_probabilities

if __name__ == "__main__":
    run_predictions()
