"""
Feature engineering for NHL player valuation.

Creates rate-based offensive metrics used by the predictive models.
"""

import numpy as np
import pandas as pd


def add_per60_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add total minutes and offensive production rates per 60 minutes."""
    df = df.copy()

    # timeOnIcePerGame is stored in seconds
    df["total_minutes"] = (
        df["timeOnIcePerGame"] / 60 * df["gamesPlayed"]
    )

    df["goals_per_60"] = (
        df["goals"] / df["total_minutes"]
    ) * 60

    df["points_per_60"] = (
        df["points"] / df["total_minutes"]
    ) * 60

    df["assists_per_60"] = (
        df["assists"] / df["total_minutes"]
    ) * 60

    df["toi_per_game"] = df["timeOnIcePerGame"] / 60

    per60_columns = [
        "goals_per_60",
        "points_per_60",
        "assists_per_60",
    ]

    df[per60_columns] = (
        df[per60_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run the feature-engineering pipeline."""
    return add_per60_metrics(df)
