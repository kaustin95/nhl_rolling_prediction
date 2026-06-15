# NHL Forward Prediction

An automated NHL game prediction system that uses ELO ratings to calculate win probabilities and derived betting markets. The system pulls historical data from the NHL API, generates predictions for upcoming games, and compares them against actual betting odds from TheOddsAPI.

## Features

- **ELO Rating System**: Maintains team ELO ratings based on historical game results (utilising 538 approach)
- **Win Probability Calculations**: Generates pregame win probabilities for upcoming matches utilising ELO and bivariate poisson distributions 
- **Derived Markets**: Calculates spreads and totals based on predicted outcomes
- **Odds Comparison**: Fetches real betting odds from TheOddsAPI for comparison
- **Automated Daily Updates**: Designed to run automatically via GitHub Actions
- **Historical Tracking**: Maintains master files tracking all predictions and results over time

## Project Structure

```
forward_prediction/
├── data/
│   ├── forward_prediction/      # Daily and master prediction outputs
│   ├── historic_data/           # Historical NHL game data
│   └── schedule/                # Upcoming game schedules
├── scripts/
│   ├── run_nhl_predictions.py           # Main orchestration script
│   ├── pull_historic_match_level_cache.py  # Historical data processing
│   ├── pull_schedule.py                 # Fetch upcoming games
│   ├── calculate_pregame_odds.py        # Generate predictions
│   ├── pull_odds_api.py                 # Fetch betting odds
│   └── add_game_winner_to_master.py     # Update results
├── nhl_checkpoints/             # ELO rating checkpoints
├── notebooks/                   # Development notebooks
└── documentation/              # Project documentation
```

## Setup

### Prerequisites

- Python 3.8+
- TheOddsAPI key (get one at https://the-odds-api.com/)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/nhl_forward_prediction.git
cd nhl_forward_prediction
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Set up your API key:
   - Copy `.env.example` to `.env`
   - Add your TheOddsAPI key to the `.env` file:
     ```
     ODDS_API_KEY=your_api_key_here
     ```

### Local Testing

Run the prediction pipeline locally:

```bash
python -m scripts.run_nhl_predictions
```

This will:
1. Update historical data with any new games
2. Fetch the upcoming schedule (next 2 days)
3. Generate win probabilities and derived markets
4. Pull current betting odds
5. Save results to daily and master files

## Automated Daily Runs

The project is configured to run automatically every day at 10 AM UTC via GitHub Actions.

### Setting up GitHub Actions

1. Go to your repository Settings → Secrets and variables → Actions
2. Click "New repository secret"
3. Add a secret named `ODDS_API_KEY` with your API key as the value
4. The workflow will run automatically at the scheduled time

### Manual Trigger

You can also trigger a run manually:
1. Go to the "Actions" tab in your repository
2. Select "NHL Daily Predictions"
3. Click "Run workflow"

## Output Files

The system generates several output files:

### Daily Files (in `data/forward_prediction/`)
- `nhl_pregame_matchwinner_YYYYMMDD.csv` - Today's match winner predictions
- `nhl_pregame_probabilities_YYYYMMDD.json` - Today's full predictions with all markets
- `nhl_pregame_odds_YYYYMMDD.json` - Today's actual betting odds

### Master Files (accumulating history)
- `master_nhl_pregame_matchwinner.csv` - All match winner predictions
- `master_pregame_odds.json` - All betting odds fetched
- `master_nhl_pregame_probabilities.json` - All predictions with derived markets

## How It Works

1. **Historical Data Processing**: Pulls NHL API data and processes game results to maintain up-to-date ELO ratings
2. **Schedule Fetching**: Gets upcoming games for the next 2 days
3. **Prediction Generation**: Uses team ELO ratings to calculate:
   - Win probabilities
   - Expected goal totals
   - Spread predictions
4. **Odds Integration**: Fetches current betting market odds for comparison
5. **Results Tracking**: Updates master files and adds actual game results when available

## API Usage

- **NHL API**: Free, no key required
- **TheOddsAPI**: Requires API key, has usage limits (500 requests/month on free tier)

## Contributing

Feel free to open issues or submit pull requests for improvements!

## License

MIT License
