"""
Visualizations for NHL player salary valuation.

Creates portfolio-ready figures from model predictions and
player performance data.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

VALUATION_INPUT = (
    ROOT
    / "outputs"
    / "results"
    / "player_model_valuation.csv"
)

PERFORMANCE_INPUT = (
    ROOT
    / "data"
    / "processed"
    / "contract_valuation_dataset.csv"
)

OUTPUT = ROOT / "outputs" / "figures"

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)


def main():
    """Generate model-based salary valuation figures."""

    valuation = pd.read_csv(
        VALUATION_INPUT
    )

    valuation = valuation.dropna(
        subset=[
            "AAV",
            "predicted_aav",
            "value_gap",
        ]
    ).copy()

    # ---------------------------------------------------------
    # 1. Predicted AAV vs Actual AAV
    # ---------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.scatter(
        valuation["AAV"] / 1_000_000,
        valuation["predicted_aav"] / 1_000_000,
        alpha=0.65,
    )

    maximum = max(
        valuation["AAV"].max(),
        valuation["predicted_aav"].max(),
    ) / 1_000_000

    plt.plot(
        [0, maximum],
        [0, maximum],
        linestyle="--",
    )

    plt.xlabel("Actual AAV ($M)")
    plt.ylabel("Model-implied AAV ($M)")
    plt.title(
        "Model-Implied AAV vs. Actual AAV"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "predicted_vs_actual_aav.png",
        dpi=300,
    )

    plt.close()

    # ---------------------------------------------------------
    # 2. Salary prediction error distribution
    # ---------------------------------------------------------

    errors = (
        valuation["predicted_aav"]
        - valuation["AAV"]
    ) / 1_000_000

    plt.figure(figsize=(10, 6))

    plt.hist(
        errors,
        bins=30,
    )

    plt.axvline(
        0,
        linestyle="--",
    )

    plt.xlabel(
        "Prediction Error ($M)"
    )

    plt.ylabel(
        "Number of Player-Contracts"
    )

    plt.title(
        "Distribution of Salary Prediction Errors"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "salary_prediction_error_distribution.png",
        dpi=300,
    )

    plt.close()

    # ---------------------------------------------------------
    # 3. Model-based value gap distribution
    # ---------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.hist(
        valuation["value_gap"] / 1_000_000,
        bins=30,
    )

    plt.axvline(
        0,
        linestyle="--",
    )

    plt.xlabel(
        "Model-Implied AAV - Actual AAV ($M)"
    )

    plt.ylabel(
        "Number of Player-Contracts"
    )

    plt.title(
        "Distribution of Model-Based Salary Gaps"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "value_gap_distribution.png",
        dpi=300,
    )

    plt.close()

    # ---------------------------------------------------------
    # 4. Value gap by position group
    # ---------------------------------------------------------

    position_summary = (
        valuation
        .groupby("position_group")["value_gap"]
        .mean()
        .sort_values()
    )

    plt.figure(figsize=(9, 6))

    plt.bar(
        position_summary.index,
        position_summary.values / 1_000_000,
    )

    plt.axhline(
        0,
        linestyle="--",
    )

    plt.xlabel(
        "Position Group"
    )

    plt.ylabel(
        "Average Salary Gap ($M)"
    )

    plt.title(
        "Average Model-Based Salary Gap by Position"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "value_gap_by_position.png",
        dpi=300,
    )

    plt.close()

    # ---------------------------------------------------------
    # 5. Prediction error by age group
    # ---------------------------------------------------------

    age_bins = [
        0,
        23,
        27,
        31,
        35,
        100,
    ]

    age_labels = [
        "Under 23",
        "23-26",
        "27-30",
        "31-34",
        "35+",
    ]

    valuation["age_group"] = pd.cut(
        valuation["age"],
        bins=age_bins,
        labels=age_labels,
        right=False,
    )

    valuation["absolute_error"] = (
        valuation["value_gap"].abs()
    )

    age_error = (
        valuation
        .groupby(
            "age_group",
            observed=False,
        )["absolute_error"]
        .mean()
    )

    plt.figure(figsize=(9, 6))

    plt.bar(
        age_error.index.astype(str),
        age_error.values / 1_000_000,
    )

    plt.xlabel(
        "Age Group"
    )

    plt.ylabel(
        "Mean Absolute Error ($M)"
    )

    plt.title(
        "Salary Prediction Error by Age Group"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "prediction_error_by_age.png",
        dpi=300,
    )

    plt.close()

    # ---------------------------------------------------------
    # 6. Offensive production vs actual AAV
    # ---------------------------------------------------------

    performance = pd.read_csv(
        PERFORMANCE_INPUT
    )

    performance = performance.dropna(
        subset=[
            "AAV",
            "points_per_60",
        ]
    ).copy()

    plt.figure(figsize=(10, 6))

    plt.scatter(
        performance["points_per_60"],
        performance["AAV"] / 1_000_000,
        alpha=0.55,
    )

    plt.xlabel(
        "Points per 60 Minutes"
    )

    plt.ylabel(
        "Actual AAV ($M)"
    )

    plt.title(
        "Offensive Production vs. NHL Salary"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "points_per_60_vs_aav.png",
        dpi=300,
    )

    plt.close()

    print(
        f"Figures written to: {OUTPUT}"
    )


if __name__ == "__main__":
    main()
