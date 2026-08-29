"""
NHL Player Valuation & Contract Risk Model
-------------------------------------------
Data acquisition module.

Retrieves NHL player statistics from the official NHL Stats API.
"""

import requests
import pandas as pd


NHL_STATS_URL = "https://api.nhle.com/stats/rest/en"


def fetch_nhl_skater_stats(
    season: str,
    limit: int = -1
) -> pd.DataFrame:
    """
    Retrieve NHL regular-season skater statistics for a given season.

    Parameters
    ----------
    season : str
        NHL season in YYYY-YYYY format, e.g. "2024-2025".

    limit : int
        Number of records to retrieve.
        -1 retrieves all available records.

    Returns
    -------
    pd.DataFrame
        Player-level NHL statistics.
    """

    url = f"{NHL_STATS_URL}/skater/summary"

    params = {
        "isAggregate": "false",
        "isGame": "false",
        "start": 0,
        "limit": limit,
        "sort": "points",
        "dir": "desc",
        "cayenneExp": f"seasonId={season.replace('-', '')} and gameTypeId=2",
    }

    response = requests.get(
        url,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    if "data" not in data:
        raise ValueError("Unexpected NHL API response format.")

    df = pd.DataFrame(data["data"])

    if df.empty:
        raise ValueError(
            f"No NHL player data found for season {season}."
        )

    return df
if __name__ == "__main__":

    seasons = [
        "2015-2016",
        "2016-2017",
        "2017-2018",
        "2018-2019",
        "2019-2020",
        "2020-2021",
        "2021-2022",
        "2022-2023",
        "2023-2024",
        "2024-2025",
    ]

    for season in seasons:

        print(f"\nDownloading {season}...")

        try:
            df = fetch_nhl_skater_stats(season)

            output_path = f"data/raw/nhl_skater_stats_{season}.csv"

            df.to_csv(output_path, index=False)

            print(
                f"Success: {len(df):,} player-season records "
                f"saved to {output_path}"
            )

        except Exception as error:
            print(f"Failed to download {season}: {error}")

    season = "2024-2025"

    df = fetch_nhl_skater_stats(season)

    print(f"Retrieved {len(df):,} player-season records.")
    print()
    print(df.head())

    output_path = f"data/raw/nhl_skater_stats_{season}.csv"

    df.to_csv(output_path, index=False)

    print(f"Saved raw data to: {output_path}")