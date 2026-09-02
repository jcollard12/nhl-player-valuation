"""
Feature engineering for NHL player valuation.

Creates per-60 metrics, advanced offensive features,
position-adjusted z-scores, and composite offensive scores.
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


def add_advanced_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add power-play, even-strength, and shooting efficiency metrics."""
    df = df.copy()

    df["pp_points_share"] = (
        df["ppPoints"] / df["points"]
    )

    df["ev_points_share"] = (
        df["evPoints"] / df["points"]
    )

    df["shooting_efficiency"] = (
        df["goals"] / df["shots"]
    )

    feature_columns = [
        "pp_points_share",
        "ev_points_share",
        "shooting_efficiency",
    ]

    df[feature_columns] = (
        df[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    return df


def _position_zscore(series: pd.Series) -> pd.Series:
    """Calculate a z-score within a position group."""
    std = series.std()

    if std == 0 or pd.isna(std):
        return pd.Series(0, index=series.index)

    return (series - series.mean()) / std


def add_position_adjusted_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add position-adjusted z-scores for offensive production."""
    df = df.copy()

    # Standardise within a season as well as position.  The league scoring
    # environment changes over time, so pooling seasons would make the score
    # partly measure the era rather than the player's relative performance.
    groups = ["positionCode"]
    if "season" in df.columns:
        groups.insert(0, "season")

    df["points_per_60_z"] = (
        df.groupby(groups)["points_per_60"]
        .transform(_position_zscore)
    )

    df["goals_per_60_z"] = (
        df.groupby(groups)["goals_per_60"]
        .transform(_position_zscore)
    )

    df["assists_per_60_z"] = (
        df.groupby(groups)["assists_per_60"]
        .transform(_position_zscore)
    )

    return df


def add_offensive_score(df: pd.DataFrame) -> pd.DataFrame:
    """Create the composite offensive performance score."""
    df = df.copy()

    df["offensive_score"] = (
        0.50 * df["points_per_60_z"]
        + 0.25 * df["goals_per_60_z"]
        + 0.25 * df["assists_per_60_z"]
    )

    # Exclude players with fewer than 20 games
    df.loc[df["gamesPlayed"] < 20, "offensive_score"] = np.nan

    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run the complete feature-engineering pipeline."""
    df = add_per60_metrics(df)
    df = add_advanced_features(df)
    df = add_position_adjusted_metrics(df)
    df = add_offensive_score(df)

    return df
