"""
Analysis of NHL player salary valuation results.

Uses walk-forward model metrics for model evaluation and
player-level predictions for salary-gap analysis.
"""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

VALUATION_INPUT = (
    ROOT
    / "outputs"
    / "results"
    / "player_model_valuation.csv"
)

SALARY_METRICS_INPUT = (
    ROOT
    / "outputs"
    / "salary_model_comparison.csv"
)

PERFORMANCE_METRICS_INPUT = (
    ROOT
    / "outputs"
    / "performance_model_comparison.csv"
)


def main():
    valuation = pd.read_csv(VALUATION_INPUT)
    salary_metrics = pd.read_csv(SALARY_METRICS_INPUT)

    print("\n=== DATASET SUMMARY ===\n")

    print(f"Player-contract observations: {len(valuation)}")
    print(
        "Seasons: "
        f"{valuation['performance_season'].min()} to "
        f"{valuation['performance_season'].max()}"
    )
    print(f"Average AAV: ${valuation['AAV'].mean():,.0f}")
    print(
        f"Average predicted AAV: "
        f"${valuation['predicted_aav'].mean():,.0f}"
    )
    print(
        f"Average value gap: "
        f"${valuation['value_gap'].mean():,.0f}"
    )

    # ---------------------------------------------------------
    # Official salary-model validation
    # ---------------------------------------------------------

    print("\n=== SALARY MODEL WALK-FORWARD VALIDATION ===\n")

    print(
        salary_metrics[
            [
                "model",
                "season",
                "n_test",
                "mae",
                "rmse",
                "r2",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )

    print("\n=== AVERAGE SALARY MODEL PERFORMANCE ===\n")

    salary_summary = (
        salary_metrics
        .groupby("model")
        .agg(
            MAE=("mae", "mean"),
            RMSE=("rmse", "mean"),
            R2=("r2", "mean"),
        )
        .sort_values("MAE")
    )

    print(
        salary_summary
        .round(3)
        .to_string()
    )

    selected_model = (
        salary_summary
        .index[0]
    )

    print(
        f"\nSelected salary model by mean MAE: "
        f"{selected_model}"
    )

    # ---------------------------------------------------------
    # Value gap distribution
    # ---------------------------------------------------------

    print("\n=== VALUE GAP DISTRIBUTION ===\n")

    print(
        valuation["value_gap"]
        .describe()
        .round(0)
        .to_string()
    )

    # ---------------------------------------------------------
    # Largest positive gaps
    # ---------------------------------------------------------

    print("\n=== LARGEST POSITIVE VALUE GAPS ===\n")

    positive = (
        valuation[
            [
                "skaterFullName",
                "positionCode",
                "performance_season",
                "age",
                "AAV",
                "predicted_aav",
                "value_gap",
                "relative_gap",
            ]
        ]
        .sort_values(
            "value_gap",
            ascending=False,
        )
        .head(10)
    )

    print(
        positive
        .to_string(index=False)
    )

    # ---------------------------------------------------------
    # Largest negative gaps
    # ---------------------------------------------------------

    print("\n=== LARGEST NEGATIVE VALUE GAPS ===\n")

    negative = (
        valuation[
            [
                "skaterFullName",
                "positionCode",
                "performance_season",
                "age",
                "AAV",
                "predicted_aav",
                "value_gap",
                "relative_gap",
            ]
        ]
        .sort_values(
            "value_gap",
            ascending=True,
        )
        .head(10)
    )

    print(
        negative
        .to_string(index=False)
    )

    # ---------------------------------------------------------
    # Error by position
    # ---------------------------------------------------------

    print("\n=== MODEL ERROR BY POSITION ===\n")

    position_analysis = (
        valuation
        .groupby("positionCode")
        .agg(
            contracts=("AAV", "count"),
            avg_AAV=("AAV", "mean"),
            avg_predicted_AAV=("predicted_aav", "mean"),
            avg_value_gap=("value_gap", "mean"),
            MAE=("value_gap", lambda x: x.abs().mean()),
        )
        .sort_values("MAE")
    )

    print(
        position_analysis
        .round(0)
        .to_string()
    )

    # ---------------------------------------------------------
    # Error by age group
    # ---------------------------------------------------------

    print("\n=== MODEL ERROR BY AGE GROUP ===\n")

    valuation["age_group"] = pd.cut(
        valuation["age"],
        bins=[0, 22, 26, 30, 34, 100],
        labels=[
            "Under 23",
            "23-26",
            "27-30",
            "31-34",
            "35+",
        ],
    )

    age_analysis = (
        valuation
        .groupby(
            "age_group",
            observed=False,
        )
        .agg(
            contracts=("AAV", "count"),
            avg_AAV=("AAV", "mean"),
            avg_predicted_AAV=("predicted_aav", "mean"),
            avg_value_gap=("value_gap", "mean"),
            MAE=("value_gap", lambda x: x.abs().mean()),
        )
    )

    print(
        age_analysis
        .round(0)
        .to_string()
    )

    # ---------------------------------------------------------
    # Error by salary level
    # ---------------------------------------------------------

    print("\n=== MODEL ERROR BY SALARY LEVEL ===\n")

    valuation["salary_group"] = pd.cut(
        valuation["AAV"],
        bins=[
            0,
            2_000_000,
            5_000_000,
            8_000_000,
            float("inf"),
        ],
        labels=[
            "Under $2M",
            "$2M-$5M",
            "$5M-$8M",
            "$8M+",
        ],
    )

    salary_analysis = (
        valuation
        .groupby(
            "salary_group",
            observed=False,
        )
        .agg(
            contracts=("AAV", "count"),
            avg_AAV=("AAV", "mean"),
            avg_predicted_AAV=("predicted_aav", "mean"),
            avg_value_gap=("value_gap", "mean"),
            MAE=("value_gap", lambda x: x.abs().mean()),
        )
    )

    print(
        salary_analysis
        .round(0)
        .to_string()
    )

    # ---------------------------------------------------------
    # Correlations
    # ---------------------------------------------------------

    print("\n=== CORRELATIONS ===\n")

    correlation_columns = [
        "AAV",
        "predicted_aav",
        "value_gap",
        "age",
    ]

    print(
        valuation[correlation_columns]
        .corr()
        .round(3)
        .to_string()
    )

    # ---------------------------------------------------------
    # Performance model validation
    # ---------------------------------------------------------

    if PERFORMANCE_METRICS_INPUT.exists():
        performance_metrics = pd.read_csv(
            PERFORMANCE_METRICS_INPUT
        )

        print(
            "\n=== PERFORMANCE MODEL "
            "WALK-FORWARD VALIDATION ===\n"
        )

        print(
            performance_metrics
            .round(3)
            .to_string(index=False)
        )

        print(
            "\n=== AVERAGE PERFORMANCE MODEL "
            "PERFORMANCE ===\n"
        )

        performance_summary = (
            performance_metrics
            .groupby("model")
            .agg(
                MAE=("mae", "mean"),
                R2=("r2", "mean"),
            )
            .sort_values("MAE")
        )

        print(
            performance_summary
            .round(3)
            .to_string()
        )


if __name__ == "__main__":
    main()

