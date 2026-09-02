"""End-to-end, reproducible NHL player valuation workflow."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.features import build_features
from src.matching import match_contracts, season_age


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

PERFORMANCE_FEATURES = ["age", "points_per_60", "goals_per_60", "assists_per_60", "offensive_score", "gamesPlayed", "total_minutes", "positionCode"]
VALUE_FEATURES = ["age", "points_per_60", "goals_per_60", "assists_per_60", "offensive_score", "gamesPlayed", "total_minutes", "positionCode", "term"]


def load_stats() -> pd.DataFrame:
    frames = []
    for file in sorted(RAW.glob("nhl_skater_stats_*.csv")):
        frames.append(pd.read_csv(file).assign(season=file.stem.replace("nhl_skater_stats_", "")))
    if not frames:
        raise FileNotFoundError("No NHL skater-stat CSV files found in data/raw.")
    return pd.concat(frames, ignore_index=True)


def model_pipeline(features: list[str]) -> Pipeline:
    categorical = [column for column in features if column == "positionCode"]
    numeric = [column for column in features if column not in categorical]
    prep = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("position", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    return Pipeline([("prepare", prep), ("model", RandomForestRegressor(n_estimators=400, min_samples_leaf=4, max_features=0.8, random_state=42, n_jobs=-1))])


def metrics(model: Pipeline, train: pd.DataFrame, test: pd.DataFrame, features: list[str], target: str) -> dict:
    model.fit(train[features], train[target])
    predicted = model.predict(test[features])
    return {"train_rows": int(len(train)), "test_rows": int(len(test)), "mae": round(float(mean_absolute_error(test[target], predicted)), 4), "r2": round(float(r2_score(test[target], predicted)), 4)}


def run() -> dict:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    raw_stats = load_stats()
    birthdates = pd.read_csv(RAW / "player_birthdates.csv")
    stats = raw_stats.merge(birthdates, on="playerId", how="left", validate="many_to_one")
    stats["age"] = season_age(stats["birthDate"], stats["season"])
    stats = build_features(stats)
    stats.to_csv(PROCESSED / "player_season_features.csv", index=False)

    contracts = pd.read_csv(RAW / "nhl_contracts_588.csv")
    matches = match_contracts(contracts, raw_stats, birthdates)
    matches.all_matches.to_csv(RAW / "contract_player_matches_audit.csv", index=False)
    matches.clean_matches.to_csv(RAW / "contract_player_matches_clean.csv", index=False)

    # Join engineered season features using the durable NHL player id, not a name.
    valuation = matches.clean_matches.merge(stats, left_on=["playerId", "performance_season"], right_on=["playerId", "season"], how="left", validate="many_to_one", suffixes=("_contract", ""))
    valuation = valuation.dropna(subset=["cap_pct", "points_per_60", "age"]).copy()
    valuation.to_csv(PROCESSED / "contract_valuation_dataset.csv", index=False)

    # Only consecutive seasons form genuine next-season observations.
    next_stats = stats[["playerId", "season", "points_per_60"]].copy()
    next_stats["previous_season"] = (next_stats["season"].str[:4].astype(int) - 1).astype(str) + "-" + (next_stats["season"].str[:4].astype(int)).astype(str)
    transitions = stats.merge(next_stats[["playerId", "previous_season", "points_per_60"]], left_on=["playerId", "season"], right_on=["playerId", "previous_season"], how="inner", suffixes=("", "_next"))
    transitions = transitions.loc[transitions["gamesPlayed"].ge(20)].dropna(subset=PERFORMANCE_FEATURES + ["points_per_60_next"])
    transitions.to_csv(PROCESSED / "performance_transitions.csv", index=False)

    performance_train = transitions.loc[transitions["season"].lt("2023-2024")]
    performance_test = transitions.loc[transitions["season"].eq("2023-2024")]
    value_train = valuation.loc[valuation["performance_season"].lt("2019-2020")]
    value_test = valuation.loc[valuation["performance_season"].eq("2019-2020")]
    if performance_train.empty or performance_test.empty or value_train.empty or value_test.empty:
        raise ValueError("A required time-based train/test split is empty.")

    summary = {
        "matching": {"contracts": int(len(contracts)), "season_coverage": int(contracts["performance_season"].isin(raw_stats["season"]).sum()), "accepted": int(matches.all_matches["match_status"].eq("matched").sum()), "clean": int(len(matches.clean_matches))},
        "performance_model": metrics(model_pipeline(PERFORMANCE_FEATURES), performance_train, performance_test, PERFORMANCE_FEATURES, "points_per_60_next"),
        "valuation_model": metrics(model_pipeline(VALUE_FEATURES), value_train, value_test, VALUE_FEATURES, "cap_pct"),
    }
    (OUTPUTS / "model_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
