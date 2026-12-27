# NHL Player Contract Valuation — Model Card

## Model purpose

This project estimates the relationship between NHL player performance and historical market compensation.

The salary model estimates a player's salary-cap percentage from observed player characteristics and performance, then converts that estimate into a model-implied AAV.

The model is intended for:

- Historical contract analysis
- Quantitative valuation
- Model comparison
- Out-of-sample prediction analysis
- Demonstration of time-aware predictive modeling

It is **not** intended to determine a player's objective or intrinsic value.

---

## Data

The project uses NHL skater data from the 2015-16 through 2024-25 seasons.

The source data contains approximately 9,177 player-season observations and 588 historical contracts.

The final contract valuation dataset contains 467 observations after:

1. Contract-player matching
2. Clean-match validation
3. Restricting observations to players with at least 20 games played

The GP ≥ 20 rule is used to reduce the influence of unstable small-sample rate statistics.

Goaltenders are excluded.

---

## Features

The final models use:

- Age
- Position
- Games played
- Total minutes
- Time on ice per game (salary model only)
- Points/60
- Goals/60
- Assists/60

Points/60, Goals/60, and Assists/60 are calculated from total minutes played.

No composite "Offensive Score" is used in the final pipeline.

---

## Contract matching

Contract records are matched to player-season observations using multiple pieces of evidence.

The matching procedure considers:

- Normalized player names
- Season
- Games played
- Goals
- Assists
- Points
- Time on ice
- Per-game rates
- Position
- Age
- Name similarity

The current matching pipeline produces:

```text
588 source contracts
496 accepted matches
488 clean matches
467 final valuation observations
```

Accepted matches with age discrepancies greater than two years are preserved for audit purposes but excluded from the clean modeling dataset.

The matching audit is designed to make the contract linkage process inspectable rather than relying on name matching alone.

---

## Performance model

The performance analysis predicts three next-season offensive rates:

- Points/60
- Goals/60
- Assists/60

The models compared are:

- Ridge Regression
- Random Forest
- Gradient Boosting

Performance is evaluated using walk-forward validation.

For each target season, only earlier seasons are used for training.

Average performance results:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Ridge | 0.272 | 0.354 | 0.622 |
| Gradient Boosting | 0.274 | 0.359 | 0.612 |
| Random Forest | 0.276 | 0.361 | 0.609 |

The performance model is a separate analysis. Its predictions are not fed into the salary model.

---

## Salary model

The salary model predicts:

```text
Cap Percentage = AAV / NHL Salary Cap × 100
```

The models compared are:

- Ridge Regression
- Random Forest
- Gradient Boosting

The salary model also uses walk-forward validation.

Average results:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Gradient Boosting | 1.181 | 1.570 | 0.664 |
| Ridge | 1.260 | 1.630 | 0.618 |
| Random Forest | 1.274 | 1.686 | 0.617 |
| Baseline (points per game only) | 1.706 | 2.068 | 0.389 |

The current pipeline selects Gradient Boosting based on the lowest average MAE.

Predicted cap percentage is converted to AAV using:

```text
Predicted AAV = Predicted Cap % × Salary Cap / 100
```

---

## Validation design

The project uses temporal walk-forward validation rather than a random train/test split.

This prevents later seasons from being used to predict earlier seasons.

The general structure is:

```text
Train: earlier seasons
Test:  current season
```

The process is repeated across the available evaluation seasons.

The first valuation season does not receive a model prediction because no earlier training season is available.

---

## Value gap

For observations with a salary prediction:

```text
Value gap = Model-implied AAV − Observed AAV
```

A positive gap means:

```text
Model-implied AAV > Observed AAV
```

A negative gap means:

```text
Model-implied AAV < Observed AAV
```

The value gap should be interpreted as a model residual or valuation difference.

It should not be interpreted as proof that a player was objectively overpaid or underpaid.

---

## Known limitations

### Feature limitations

The salary model does not explicitly include:

- Team context
- Free-agent status
- RFA/UFA status
- Contract timing
- Previous contract
- Team salary-cap space
- Contract term
- No-trade protection
- Defensive impact
- Special-teams usage
- Playoff performance
- Leadership
- Negotiating leverage
- Market conditions

### Sample limitations

The model uses a relatively small historical contract sample compared with the full NHL contract market.

The analysis is also limited to skaters.

### Model limitations

The salary model is a Gradient Boosting regressor with no constraint on its output.

Therefore, theoretically infeasible predictions such as negative salary-cap percentages can occur.

Predicted salaries should therefore be treated as model-implied values rather than literal salary recommendations.

### Temporal limitations

The model is trained and evaluated on historical data.

Its results should not automatically be interpreted as forecasts of the 2026 NHL contract market.

### Causal limitations

The analysis identifies predictive relationships.

It does not establish causal relationships between individual player statistics and contract compensation.

---

## Appropriate use

Appropriate uses include:

- Comparing model-implied and observed historical compensation
- Studying salary-cap normalized contracts
- Demonstrating temporal machine-learning validation
- Investigating model error
- Exploring the relationship between performance and compensation

Inappropriate uses include:

- Determining a player's "true" market value
- Making contract decisions without additional information
- Treating the model-implied salary as a guaranteed fair salary
- Making causal claims about salary determinants
- Forecasting the current NHL market without retraining and validating on current data

---

## Reproducibility

The complete workflow can be run from the repository root with:

```bash
.venv/bin/python run_pipeline.py
```

Tests can be run with:

```bash
.venv/bin/python -m pytest -q
```

The current test suite passes with:

```text
2 passed
```
