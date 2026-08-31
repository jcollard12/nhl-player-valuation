import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


VALUE_FEATURES = [
    "points_per_60",
    "age",
    "TOI/G",
]


def train_value_model(contracts_path):
    """
    Train the NHL salary-cap valuation model.

    Target:
        cap_pct

    Features:
        points_per_60
        age
        TOI/G
    """

    contracts = pd.read_csv(contracts_path)

    # Recreate Points/60 using the same calculation as the
    # performance pipeline.
    contracts["total_minutes"] = contracts["TOI/G"] * contracts["GP"]

    contracts["points_per_60"] = (
        contracts["P"] / contracts["total_minutes"] * 60
    )

    contracts = (
        contracts
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=VALUE_FEATURES + ["cap_pct"])
    )

    X = contracts[VALUE_FEATURES].copy()
    y = contracts["cap_pct"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    value_model = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )

    value_model.fit(X_train, y_train)

    return value_model, X_train, X_test, y_train, y_test, contracts


def predict_fair_value(
    value_model,
    points_per_60_projected,
    age,
    toi_per_game,
    target_season,
    cap_map,
):
    """
    Convert projected player performance into fair AAV.

    Parameters
    ----------
    value_model : trained RandomForestRegressor
    points_per_60_projected : float
        Projected Points/60 from the performance model.
    age : float
        Player age at the start of the target season.
    toi_per_game : float
        Average ice time per game.
    target_season : str
        Season used to select the salary cap.
    cap_map : dict
        Mapping of season -> salary cap in dollars.

    Returns
    -------
    predicted_cap_pct : float
    predicted_aav : float
    """

    X_new = pd.DataFrame(
        [{
            "points_per_60": points_per_60_projected,
            "age": age,
            "TOI/G": toi_per_game,
        }]
    )

    predicted_cap_pct = value_model.predict(X_new)[0]

    salary_cap = cap_map[target_season]

    predicted_aav = (
        predicted_cap_pct / 100 * salary_cap
    )

    return predicted_cap_pct, predicted_aav
