import requests
import pandas as pd
import time

# helper to flatten nested fields
def flatten_field(value):
    if isinstance(value, dict) and "default" in value:
        return value["default"]
    return value

def pull_team_rosters():

    print("Fetching team rosters...")
    team_abbrevs = ['NJD', 'NYI', 'NYR', 'PHI', 'PIT', 'BOS', 'BUF', 'MTL', 'OTT', 'TOR', 
                    'CAR', 'FLA', 'TBL', 'WSH', 'CHI', 'DET', 'NSH', 'STL', 'CGY', 'COL', 
                    'EDM', 'VAN', 'ANA', 'DAL', 'LAK', 'SJS', 'CBJ', 'MIN', 'WPG', 'VGK', 
                    'SEA', 'UTA', 'UTA']

    all_players = []

    for team in team_abbrevs:
        try:
            url = f"https://api-web.nhle.com/v1/roster/{team}/current"
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            data = r.json()
            
            for pos, players in data.items():
                for player in players:
                    flat_player = {k: flatten_field(v) for k, v in player.items()}
                    flat_player['position'] = pos
                    flat_player['team'] = team
                    all_players.append(flat_player)

            time.sleep(0.5)  # avoid 429 by adding a short pause

        except requests.HTTPError as e:
            print(f"Skipping {team}: {e}")  # skip teams that throw errors

    # convert to DataFrame
    df = pd.DataFrame(all_players)
    df['fullName'] = df['firstName'] + ' ' + df['lastName']

    # subset columns
    columns = ['id', 'firstName', 'lastName', 'fullName', 'sweaterNumber', 'positionCode', 
            'position', 'shootsCatches', 'heightInCentimeters', 'weightInKilograms', 'team']
    df = df[columns]

    # column rename lowercase and _ 
    col_rename = {
        "id": "player_id",
        "firstName": "first_name",
        "lastName": "last_name",
        "fullName": "full_name",
        "sweaterNumber": "sweater_number",
        "positionCode": "position_code",
        "shootsCatches": "shoots_catches",
        "heightInCentimeters": "height_in_cm",
        "weightInKilograms": "weight_in_kg"}

    df.rename(columns=col_rename, inplace=True)

    return df
