from datetime import datetime
import pytz
import re
import pandas as pd
import requests
from bs4 import BeautifulSoup

def fetch_lineups():
    url_today = "https://www.rotowire.com/hockey/nhl-lineups.php"
    url_tomorrow = "https://www.rotowire.com/hockey/nhl-lineups.php?date=tomorrow"

    all_data = []
    
    def scrape_page(url, date_str=None):
        response = requests.get(url)
        soup = BeautifulSoup(response.content, "html.parser")
        
        # Get the date if not provided
        if not date_str:
            date_header = soup.select_one(".page-title__secondary")
            if date_header:
                # Extract date from "Starting NHL lineups for January 21, 2026"
                date_text = date_header.text.strip()
                # Use regex to extract just the date
                match = re.search(r'([A-Za-z]+ \d+, \d{4})', date_text)
                if match:
                    date_str = match.group(1)
        
        # Process each game
        for lineup_div in soup.select(".lineup.is-nhl"):
            # Get game time (once per game)
            time_elem = lineup_div.select_one(".lineup__time")
            game_date_utc = None
            game_time_utc = None
            
            if time_elem and date_str:
                time_str = time_elem.text.strip()  # e.g., "7:00 PM ET"
                
                # Convert to UTC
                time_only = time_str.replace(" ET", "").strip()
                datetime_str = f"{date_str} {time_only}"
                
                # Parse as ET and convert to UTC
                et_tz = pytz.timezone('US/Eastern')
                try:
                    local_time = datetime.strptime(datetime_str, "%B %d, %Y %I:%M %p")
                    local_time = et_tz.localize(local_time)
                    utc_time = local_time.astimezone(pytz.UTC)
                    game_date_utc = utc_time.date()
                    game_time_utc = utc_time.time()
                except Exception as e:
                    print(f"Error parsing time: {datetime_str}, {e}")
            
            # Get skaters
            for a in lineup_div.select(".lineup__player a"):
                name = a["title"]
                pos = a.find_previous("div").text
                line = a.find_previous(class_="lineup__title").text

                lineup = a.find_previous(class_="lineup__list")["class"][-1]
                team = a.find_previous(class_=f"lineup__team {lineup}").img["alt"]

                all_data.append((team, pos, name, line, None, game_date_utc, game_time_utc))
            
            # Get goalies
            for goalie_li in lineup_div.select(".lineup__player-highlight"):
                # Get the goalie name from the link
                name_link = goalie_li.select_one(".lineup__player-highlight-name a")
                if name_link:
                    name = name_link.text.strip()
                    
                    # Get confirmation status
                    status_div = goalie_li.select_one(".flex-row.align-center")
                    if status_div:
                        status = status_div.text.strip()  # "Confirmed" or "Expected"
                    else:
                        status = "Unknown"
                    
                    # Find the team
                    lineup = goalie_li.find_previous(class_="lineup__list")["class"][-1]
                    team = goalie_li.find_previous(class_=f"lineup__team {lineup}").img["alt"]
                    
                    all_data.append((team, "G", name, "Starting Goalie", status, game_date_utc, game_time_utc))
    
    scrape_page(url_today)
    
    # For tomorrow, we need to calculate the date
    tomorrow = datetime.now() + pd.Timedelta(days=1)
    tomorrow_str = tomorrow.strftime("%B %d, %Y")
    scrape_page(url_tomorrow, date_str=tomorrow_str)

    return pd.DataFrame(all_data, columns=["team", "pos", "player", "line", "status", "game_date_utc", "game_time_utc"])