import pandas as pd

from src.features import build_features
from src.pipeline import VALUE_FEATURES, walk_forward_salary_predictions


def test_per60_and_ice_time():
    player = pd.DataFrame(
        {"timeOnIcePerGame": [1200], "gamesPlayed": [60], "goals": [20], "assists": [30], "points": [50]}
    )
    out = build_features(player).iloc[0]
    assert out["toi_per_game"] == 20
    assert out["total_minutes"] == 1200
    assert out["points_per_60"] == 2.5


def test_zero_ice_time_gives_zero_not_infinity():
    player = pd.DataFrame(
        {"timeOnIcePerGame": [0], "gamesPlayed": [0], "goals": [0], "assists": [0], "points": [0]}
    )
    assert build_features(player)["points_per_60"].iloc[0] == 0


def _sample():
    data = pd.read_csv("data/processed/contract_valuation_dataset.csv")
    return data[data["performance_season"] <= "2017-2018"].copy()


def test_first_season_has_no_prediction():
    out = walk_forward_salary_predictions(_sample(), "ridge")
    first = out["performance_season"] == out["performance_season"].min()
    assert out.loc[first, "predicted_cap_pct"].isna().all()
    assert out.loc[~first, "predicted_cap_pct"].notna().all()


def test_future_seasons_do_not_change_past_predictions():
    data = _sample()
    before = walk_forward_salary_predictions(data, "ridge")
    data.loc[data["performance_season"] == "2017-2018", "cap_pct"] *= 10
    after = walk_forward_salary_predictions(data, "ridge")
    pd.testing.assert_series_equal(before["predicted_cap_pct"], after["predicted_cap_pct"])


def test_salary_is_not_a_feature():
    assert not {"AAV", "cap_pct", "term"} & set(VALUE_FEATURES)
