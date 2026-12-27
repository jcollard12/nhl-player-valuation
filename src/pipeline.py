"""End-to-end NHL player valuation pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import build_features
from src.matching import match_contracts


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(parents=True, exist_ok=True)


# ============================================================
# FEATURES
# ============================================================

PERFORMANCE_FEATURES = [
    "age",
    "points_per_60",
    "goals_per_60",
    "assists_per_60",
    "gamesPlayed",
    "total_minutes",
    "positionCode",
]

VALUE_FEATURES = [
    "age",
    "points_per_60",
    "goals_per_60",
    "assists_per_60",
    "gamesPlayed",
    "total_minutes",
    "toi_per_game",
    "positionCode",
]

# Simple benchmark: what points per game alone can explain.
BASELINE_FEATURES = ["pointsPerGame"]


# ============================================================
# DATA LOADING
# ============================================================

def load_stats() -> pd.DataFrame:
    """Load all NHL skater-season files."""

    frames = []

    for file in sorted(
        RAW.glob("nhl_skater_stats_*.csv")
    ):
        frame = pd.read_csv(file)

        frame["season"] = file.stem.replace(
            "nhl_skater_stats_",
            "",
        )

        frames.append(frame)

    if not frames:
        raise FileNotFoundError(
            "No NHL skater-stat CSV files found."
        )

    return pd.concat(
        frames,
        ignore_index=True,
    )


def load_contracts() -> pd.DataFrame:
    """Load NHL contract data."""

    file = RAW / "nhl_contracts_588.csv"

    if not file.exists():
        raise FileNotFoundError(
            f"Contract file not found: {file}"
        )

    return pd.read_csv(file)


def load_birthdates() -> pd.DataFrame:
    """Load player birth-date information."""

    file = RAW / "player_birthdates.csv"

    if not file.exists():
        raise FileNotFoundError(
            f"Birthdate file not found: {file}"
        )

    return pd.read_csv(file)


# ============================================================
# PREPROCESSING
# ============================================================

def build_preprocessor(
    features: list[str],
) -> ColumnTransformer:
    """Build preprocessing for numerical and categorical features."""

    categorical = [
        column
        for column in features
        if column == "positionCode"
    ]

    numeric = [
        column
        for column in features
        if column not in categorical
    ]

    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="median"
                            ),
                        ),
                        (
                            "scaler",
                            StandardScaler(),
                        ),
                    ]
                ),
                numeric,
            ),
            (
                "position",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="most_frequent"
                            ),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore"
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
        ]
    )


# ============================================================
# MODEL PIPELINE
# ============================================================

def build_model_pipeline(
    features: list[str],
    model_name: str,
) -> Pipeline:
    """Build preprocessing and regression pipeline."""

    if model_name == "ridge":
        model = Ridge(
            alpha=10.0,
        )

    elif model_name == "random_forest":
        model = RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=4,
            max_features=0.8,
            random_state=42,
            n_jobs=-1,
        )

    elif model_name == "gradient_boosting":
        model = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=5,
            random_state=42,
        )

    else:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    return Pipeline(
        [
            (
                "prepare",
                build_preprocessor(features),
            ),
            (
                "model",
                model,
            ),
        ]
    )


# ============================================================
# MODEL COMPARISON
# ============================================================

def compare_models(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    target: str,
) -> list[dict]:
    """Compare regression models on one temporal test set."""

    model_names = [
        "ridge",
        "random_forest",
        "gradient_boosting",
    ]

    display_names = {
        "ridge": "Ridge",
        "random_forest": "Random Forest",
        "gradient_boosting": "Gradient Boosting",
    }

    results = []

    for model_name in model_names:

        model = build_model_pipeline(
            features,
            model_name,
        )

        model.fit(
            train[features],
            train[target],
        )

        predicted = model.predict(
            test[features]
        )

        results.append(
            {
                "model": display_names[model_name],
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                "mae": float(
                    mean_absolute_error(
                        test[target],
                        predicted,
                    )
                ),
                "rmse": float(
                    np.sqrt(
                        mean_squared_error(
                            test[target],
                            predicted,
                        )
                    )
                ),
                "r2": float(
                    r2_score(
                        test[target],
                        predicted,
                    )
                ),
            }
        )

    return results


# ============================================================
# PERFORMANCE MODEL
# ============================================================

def evaluate_performance_model(
    stats: pd.DataFrame,
) -> dict:
    """
    Evaluate next-season offensive performance
    using walk-forward validation.
    """

    data = stats.copy()

    data["birthDate"] = pd.to_datetime(
        data["birthDate"],
        errors="coerce",
    )

    season_start = pd.to_datetime(
        data["season"].str[:4] + "-10-01",
        errors="coerce",
    )

    data["age"] = (
        (season_start - data["birthDate"]).dt.days
        / 365.25
    )

    # Season in which the target performance is observed.
    start_year = (
        data["season"]
        .str[:4]
        .astype(int)
    )

    end_year = (
        data["season"]
        .str[-4:]
        .astype(int)
    )

    data["target_season"] = (
        (start_year + 1).astype(str)
        + "-"
        + (end_year + 1).astype(str)
    )

    # Next-season performance.
    target = (
        data[
            [
                "playerId",
                "season",
                "points_per_60",
                "goals_per_60",
                "assists_per_60",
            ]
        ]
        .copy()
        .rename(
            columns={
                "season": "target_season",
                "points_per_60": "target_points_per_60",
                "goals_per_60": "target_goals_per_60",
                "assists_per_60": "target_assists_per_60",
            }
        )
    )

    # Current-season features matched to next-season outcomes.
    data = data.merge(
        target,
        on=[
            "playerId",
            "target_season",
        ],
        how="inner",
    )

    target_columns = [
        "target_points_per_60",
        "target_goals_per_60",
        "target_assists_per_60",
    ]

    results = []

    seasons = sorted(
        data["target_season"].unique()
    )

    for season in seasons:

        train = data.loc[
            data["target_season"] < season
        ].copy()

        test = data.loc[
            data["target_season"] == season
        ].copy()

        if train.empty or test.empty:
            continue

        for target_column in target_columns:

            model_results = compare_models(
                train=train,
                test=test,
                features=PERFORMANCE_FEATURES,
                target=target_column,
            )

            for result in model_results:
                result["target"] = target_column
                result["target_season"] = season
                results.append(result)

    results_df = pd.DataFrame(results)

    output_path = (
        OUTPUTS
        / "performance_model_comparison.csv"
    )

    results_df.to_csv(
        output_path,
        index=False,
    )

    if results_df.empty:
        return {}

    summary = (
        results_df
        .groupby(
            ["target", "model"],
            as_index=False,
        )
        .agg(
            mae=("mae", "mean"),
            rmse=("rmse", "mean"),
            r2=("r2", "mean"),
        )
    )

    return {
        "performance_models": summary.to_dict(
            orient="records"
        )
    }


# ============================================================
# SALARY MODEL
# ============================================================

def walk_forward_salary_predictions(
    valuation: pd.DataFrame,
    model_name: str = "gradient_boosting",
) -> pd.DataFrame:
    """
    Generate salary predictions using previous seasons only.
    """

    predictions = []

    seasons = sorted(
        valuation[
            "performance_season"
        ]
        .dropna()
        .unique()
    )

    for season in seasons:

        train = valuation.loc[
            valuation["performance_season"] < season
        ].copy()

        test = valuation.loc[
            valuation["performance_season"] == season
        ].copy()

        if train.empty:
            test["predicted_cap_pct"] = np.nan
            predictions.append(test)
            continue

        model = build_model_pipeline(
            VALUE_FEATURES,
            model_name,
        )

        model.fit(
            train[VALUE_FEATURES],
            train["cap_pct"],
        )

        test["predicted_cap_pct"] = (
            model.predict(
                test[VALUE_FEATURES]
            )
        )

        predictions.append(test)

    if not predictions:
        return pd.DataFrame()

    return pd.concat(
        predictions,
        ignore_index=True,
    )


def compare_salary_models(
    valuation: pd.DataFrame,
) -> pd.DataFrame:
    """Compare salary models using walk-forward validation."""

    model_names = [
        "ridge",
        "random_forest",
        "gradient_boosting",
    ]

    results = []

    seasons = sorted(
        valuation[
            "performance_season"
        ]
        .dropna()
        .unique()
    )

    for model_name in model_names:

        for season in seasons:

            train = valuation.loc[
                valuation["performance_season"] < season
            ].copy()

            test = valuation.loc[
                valuation["performance_season"] == season
            ].copy()

            if train.empty or test.empty:
                continue

            model = build_model_pipeline(
                VALUE_FEATURES,
                model_name,
            )

            model.fit(
                train[VALUE_FEATURES],
                train["cap_pct"],
            )

            predicted = model.predict(
                test[VALUE_FEATURES]
            )

            results.append(
                {
                    "model": model_name,
                    "season": season,
                    "n_test": int(len(test)),
                    "mae": float(
                        mean_absolute_error(
                            test["cap_pct"],
                            predicted,
                        )
                    ),
                    "rmse": float(
                        np.sqrt(
                            mean_squared_error(
                                test["cap_pct"],
                                predicted,
                            )
                        )
                    ),
                    "r2": float(
                        r2_score(
                            test["cap_pct"],
                            predicted,
                        )
                    ),
                }
            )

    # Same walk-forward test for the points-only benchmark.
    for season in seasons[1:]:
        train = valuation.loc[valuation["performance_season"] < season]
        test = valuation.loc[valuation["performance_season"] == season]
        model = build_model_pipeline(BASELINE_FEATURES, "ridge")
        model.fit(train[BASELINE_FEATURES], train["cap_pct"])
        predicted = model.predict(test[BASELINE_FEATURES])
        results.append(
            {
                "model": "baseline_points_only",
                "season": season,
                "n_test": int(len(test)),
                "mae": float(mean_absolute_error(test["cap_pct"], predicted)),
                "rmse": float(np.sqrt(mean_squared_error(test["cap_pct"], predicted))),
                "r2": float(r2_score(test["cap_pct"], predicted)),
            }
        )

    return pd.DataFrame(results)


# ============================================================
# VALUE TABLE
# ============================================================

def write_value_table(
    valuation: pd.DataFrame,
    model_name: str,
) -> None:
    """Create the final salary valuation table."""

    salary_cap_file = (
        RAW / "nhl_salary_cap.csv"
    )

    salary_cap = pd.read_csv(
        salary_cap_file
    )

    cap_map = dict(
        zip(
            salary_cap["season"],
            salary_cap["salary_cap"] * 1_000_000,
        )
    )

    rankings = walk_forward_salary_predictions(
        valuation,
        model_name=model_name,
    )

    start_year = (
        rankings["performance_season"]
        .str[:4]
        .astype(int)
        .add(1)
    )

    rankings["contract_season"] = (
        start_year.astype(str)
        + "-"
        + (start_year + 1).astype(str)
    )

    rankings["salary_cap"] = (
        rankings["contract_season"]
        .map(cap_map)
    )

    rankings["actual_cap_pct"] = (
        rankings["AAV"]
        / rankings["salary_cap"]
        * 100
    )

    rankings["predicted_aav"] = (
        rankings["predicted_cap_pct"]
        / 100
        * rankings["salary_cap"]
    )

    rankings["value_gap"] = (
        rankings["predicted_aav"]
        - rankings["AAV"]
    )

    rankings["relative_gap"] = (
        rankings["value_gap"]
        / rankings["AAV"]
        * 100
    )

    rankings["valuation_label"] = np.where(
        rankings["value_gap"] >= 0,
        "Model-implied salary above observed AAV",
        "Model-implied salary below observed AAV",
    )

    columns = [
        "skaterFullName",
        "positionCode",
        "performance_season",
        "contract_season",
        "age",
        "term",
        "AAV",
        "salary_cap",
        "actual_cap_pct",
        "predicted_cap_pct",
        "predicted_aav",
        "value_gap",
        "relative_gap",
        "valuation_label",
    ]

    rankings = (
        rankings[columns]
        .sort_values(
            "value_gap",
            ascending=False,
            na_position="last",
        )
        .reset_index(drop=True)
    )

    rankings.to_csv(
        OUTPUTS / "salary_valuation_all.csv",
        index=False,
    )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main() -> None:
    """Run the complete NHL valuation pipeline."""

    print("Loading data...")

    stats = load_stats()
    contracts = load_contracts()
    birthdates = load_birthdates()

    print(
        f"Loaded {len(stats):,} player-season rows."
    )

    print(
        f"Loaded {len(contracts):,} contracts."
    )

    # --------------------------------------------------------
    # FEATURE ENGINEERING
    # --------------------------------------------------------

    print("Building features...")

    stats = build_features(stats)

    # --------------------------------------------------------
    # CONTRACT MATCHING
    # --------------------------------------------------------

    print("Matching contracts...")

    matches = match_contracts(
        contracts,
        stats,
        birthdates,
    )

    clean_matches = matches.clean_matches

    print(
        f"Accepted matches: "
        f"{len(matches.all_matches[matches.all_matches['match_status'] == 'matched'])}"
    )


    print(
        f"Clean matches: "
        f"{len(clean_matches)}"
    )

    # --------------------------------------------------------
    # BUILD VALUATION DATASET
    # --------------------------------------------------------

    valuation = clean_matches.merge(
        stats,
        left_on=[
            "playerId",
            "performance_season",
        ],
        right_on=[
            "playerId",
            "season",
        ],
        how="left",
        validate="many_to_one",
        suffixes=(
            "_contract",
            "",
        ),
    )

    valuation = valuation.dropna(
        subset=[
            "AAV",
            "cap_pct",
            "performance_season",
        ]
    )

    valuation = valuation.loc[
        valuation["gamesPlayed"] >= 20
    ].copy()

    valuation.to_csv(
        PROCESSED
        / "contract_valuation_dataset.csv",
        index=False,
    )

    print(
        f"Final valuation dataset: "
        f"{len(valuation)} rows."
    )

    # --------------------------------------------------------
    # PERFORMANCE MODEL
    # --------------------------------------------------------

    print(
        "\nEvaluating performance model..."
    )

    performance_stats = stats.merge(
        birthdates,
        on="playerId",
        how="left",
        validate="many_to_one",
    )

    performance_stats = performance_stats.loc[
        performance_stats["gamesPlayed"] >= 20
    ].copy()


    performance_metrics = (
        evaluate_performance_model(
            performance_stats
        )
    )

    # --------------------------------------------------------
    # SALARY MODEL COMPARISON
    # --------------------------------------------------------

    print(
        "\nComparing salary models..."
    )

    comparison = compare_salary_models(
        valuation
    )

    comparison.to_csv(
        OUTPUTS
        / "salary_model_comparison.csv",
        index=False,
    )

    average_comparison = (
        comparison
        .groupby("model")[
            ["mae", "rmse", "r2"]
        ]
        .mean()
        .sort_values("mae")
    )

    print(
        "\nAverage salary-model performance:"
    )

    print(
        average_comparison.to_string()
    )

    # Select the model using walk-forward MAE.
    best_model = (
        average_comparison.drop("baseline_points_only").index[0]
        if not average_comparison.empty
        else None
    )

    if best_model is None:
        raise RuntimeError(
            "No salary model could be evaluated."
        )

    print(
        f"\nSelected salary model: "
        f"{best_model}"
    )

    # --------------------------------------------------------
    # FINAL VALUATION
    # --------------------------------------------------------

    print(
        "\nGenerating valuation table..."
    )

    write_value_table(
        valuation,
        model_name=best_model,
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    metrics = {
        "matching": {
            "contracts": int(
                len(contracts)
            ),
            "accepted": int(
                len(
                    matches.all_matches[
                        matches.all_matches[
                            "match_status"
                        ] == "matched"
                    ]
                )
            ),
            "clean": int(
                len(clean_matches)
            ),
        },
        "performance_model": (
            performance_metrics
        ),
        "salary_model_comparison": (
            comparison
            .groupby("model")[
                ["mae", "rmse", "r2"]
            ]
            .mean()
            .round(4)
            .to_dict("index")
        ),
        "selected_salary_model": best_model,
    }

    with open(
        OUTPUTS / "model_metrics.json",
        "w",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=2,
        )

    print(
        "\nPipeline completed successfully."
    )


if __name__ == "__main__":
    main()
