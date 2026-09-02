"""
Contract risk features for NHL player valuation.

Calculates player age from birth date and season.
"""

import pandas as pd


def add_player_age(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate player age at the end of the NHL season.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing 'birthDate' and 'season'.

    Returns
    -------
    pd.DataFrame
        Copy of the input DataFrame with 'season_end' and 'age' added.
    """
    df = df.copy()

    df["birthDate"] = pd.to_datetime(
        df["birthDate"],
        errors="coerce"
    )

    df["season_end"] = pd.to_datetime(
        df["season"].str[:4].astype(int).astype(str) + "-06-30"
    )

    df["age"] = (
        df["season_end"] - df["birthDate"]
    ).dt.days / 365.25

    df["age"] = df["age"].round(2)

    return df
