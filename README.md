# NHL Player Contract Valuation Using Machine Learning

## Overview

This project applies predictive modeling and time-aware validation to estimate the market salary associated with NHL player performance.

The main research question is:

> **Can historical NHL player performance be used to estimate a player's expected market salary, and which contracts differ most from the model's expected value?**

The project combines NHL skater statistics, historical salary-cap data, player birth dates, and contract information to build two related but separate analyses:

1. **Performance modeling:** predict next-season offensive rates from current-season player characteristics and performance.
2. **Salary valuation:** estimate the salary-cap percentage associated with a player's observed performance and convert the prediction into a model-implied Annual Average Value (AAV).

The salary model is then used to compare **observed compensation** with **model-implied compensation**.

This project is not intended to determine a player's "true value." Instead, it provides a quantitative framework for analyzing historical market compensation and model error.

---

## Research Question

The central question is:

> **How closely can historical NHL performance characteristics explain observed player compensation?**

The project focuses on the relationship between measurable on-ice performance and NHL contract value while accounting for differences in the salary-cap environment across seasons.

The main valuation quantity is the **value gap**:

```text
Value gap = Model-implied AAV − Observed AAV
```

A positive value means the model estimated a higher salary than the observed contract. A negative value means the model estimated a lower salary.

These differences are model outputs and should not be interpreted as objective measures of whether a player was overpaid or underpaid.

---

# Data

The project uses NHL data covering the **2015-16 through 2024-25 seasons**.

### Player performance data

The player-season datasets contain NHL skater statistics including:

- Games played
- Goals
- Assists
- Points
- Time on ice
- Position
- Player ID
- Other offensive and usage statistics

The final source data contains approximately **9,177 player-season observations**.

The project focuses on **skaters** and does not include goaltenders.

### Contract data

The contract dataset contains **588 historical NHL contracts**.

Relevant variables include:

- Player name
- Position
- Contract term
- Annual Average Value (AAV)
- Salary-cap percentage
- Contract season
- Other contract information

Contracts are matched to player-season performance using a reproducible matching procedure based on player names, season information, statistical evidence, position, age, and name similarity.

The matching process produces:

```text
588 source contracts
        ↓
496 accepted matches
        ↓
488 clean matches
        ↓
467 final valuation observations
```

The final 467 observations are obtained after applying the modeling rule:

```text
Games played >= 20
```

This reduces the influence of highly volatile small-sample performance rates.

### Salary-cap data

Historical NHL salary-cap ceilings are used to normalize contract values across seasons.

The main salary target is:

```text
Cap Percentage = AAV / NHL Salary Cap × 100
```

Using salary-cap percentage allows contracts from different NHL seasons to be compared on a common scale.

---

# Methodology

The project uses a time-aware machine learning framework.

```text
Historical NHL skater data
            │
            ▼
     Feature engineering
            │
            ▼
   Contract-player matching
            │
            ▼
 Contract valuation dataset
            │
       ┌────┴────┐
       │         │
       ▼         ▼
 Performance   Salary
   model        model
       │         │
       │         ▼
       │    Predicted cap %
       │         │
       │         ▼
       │    Predicted AAV
       │         │
       │         ▼
       │      Value gap
       │
       ▼
Next-season offensive
performance analysis
```

The performance and salary models are evaluated separately. Predictions from the performance model are **not used as inputs to the salary model**.

---

# 1. Feature Engineering

The model uses player characteristics and rate-based offensive statistics.

The main features are:

- Age
- Points/60
- Goals/60
- Assists/60
- Games played
- Total minutes
- Position

### Rate statistics

Points/60, Goals/60, and Assists/60 measure offensive production relative to ice time.

```text
Points/60 = Points / Total Minutes × 60

Goals/60 = Goals / Total Minutes × 60

Assists/60 = Assists / Total Minutes × 60
```

Rate statistics help distinguish between raw production and production efficiency.

For example, two players can record the same number of points while receiving very different amounts of ice time.

### Age

Player age is calculated from birth dates using the beginning of the NHL season as the reference point.

Age is included because player performance and market compensation can vary substantially throughout an NHL career.

---

# 2. Contract Matching

Historical contracts must be connected to the correct player-season observation before they can be used for valuation.

The matching process uses several pieces of evidence:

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

The matcher produces both accepted and clean matches.

A clean match requires the player-season relationship to satisfy the matching criteria, including an age discrepancy of no more than two years.

The matching audit preserves the evidence used for each contract match.

---

# 3. Performance Modeling

The first analysis examines whether current-season performance can help predict the player's offensive rates in the following season.

The model predicts three next-season targets:

- Points/60
- Goals/60
- Assists/60

For each target season, the model is trained only using earlier seasons.

This creates a **walk-forward validation framework** rather than randomly mixing observations from different time periods.

The models compared are:

- Ridge Regression
- Random Forest
- Gradient Boosting

### Performance model results

Average results across the evaluated player-season observations:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Ridge | 0.272 | 0.354 | 0.622 |
| Gradient Boosting | 0.274 | 0.359 | 0.612 |
| Random Forest | 0.276 | 0.361 | 0.609 |

These results indicate that historical player characteristics and offensive rates contain useful information about future offensive production, while a meaningful amount of variation remains unexplained.

---

# 4. Salary Valuation Model

The second analysis estimates the salary-cap percentage associated with a player's observed performance.

The target variable is:

```text
Cap Percentage = AAV / Salary Cap × 100
```

The salary models compared are:

- Ridge Regression
- Random Forest
- Gradient Boosting

The salary model is evaluated using walk-forward validation.

For each evaluation season, the model is trained only on earlier seasons and tested on the current season.

### Salary model results

Average walk-forward performance:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Ridge | 1.316 | 1.706 | 0.590 |
| Gradient Boosting | 1.340 | 1.746 | 0.587 |
| Random Forest | 1.498 | 1.938 | 0.476 |

The current pipeline selects **Ridge Regression** based on the lowest average MAE.

The model predicts salary-cap percentage first, which is then converted into an AAV using the salary cap for the relevant season:

```text
Predicted AAV = Predicted Cap % × Salary Cap / 100
```

---

# 5. Model Validation

A key design choice is the use of **walk-forward validation**.

Instead of randomly splitting the historical observations, the model respects the chronological structure of the data.

Conceptually:

```text
Earlier seasons ─────────► Test season

2015-16
2016-17
2017-18
       │
       └──────────────► 2018-19
```

The model therefore does not use future seasons to train predictions for earlier seasons.

This is particularly important for a salary valuation problem because randomly mixing historical contracts could produce overly optimistic estimates of out-of-sample performance.

The first valuation season does not receive a salary prediction because there is no earlier training season available in the current walk-forward setup.

---

# 6. Model-Implied Salary and Value Gap

For every observation with an out-of-sample salary prediction, the pipeline calculates:

```text
Model-implied AAV
Observed AAV
Value gap
Relative gap
```

The primary valuation metric is:

```text
Value gap = Model-implied AAV − Observed AAV
```

Interpretation:

```text
Positive value gap
→ Model-implied salary > observed salary

Negative value gap
→ Model-implied salary < observed salary
```

These results describe differences between the model and the observed market outcome.

They do not establish that a contract was objectively fair, unfair, overpaid, or underpaid.

---

# Player Valuation Results

The following examples illustrate how the model behaves across different historical player profiles.

| Player | Season | Pos. | Age | GP | P/60 | G/60 | A/60 | Actual AAV | Model AAV | Value gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| David Perron | 2017–18 | L | 30 | 70 | 3.18 | 0.77 | 2.41 | $4.00M | $7.66M | +$3.66M |
| Adam Gaudette | 2019–20 | R | 24 | 59 | 2.71 | 0.99 | 1.72 | $0.95M | $4.38M | +$3.43M |
| Joe Thornton | 2019–20 | C | 41 | 70 | 1.71 | 0.39 | 1.33 | $0.70M | $3.97M | +$3.27M |
| Brayden Point | 2018–19 | C | 22 | 79 | 3.69 | 1.65 | 2.05 | $6.83M | $9.26M | +$2.43M |
| Auston Matthews | 2017–18 | C | 21 | 62 | 3.36 | 1.82 | 1.55 | $11.63M | $7.44M | −$4.19M |
| Connor McDavid | 2016–17 | C | 20 | 82 | 3.46 | 1.04 | 2.42 | $12.50M | $8.15M | −$4.35M |
| Erik Karlsson | 2018–19 | D | 29 | 53 | 2.08 | 0.14 | 1.94 | $11.50M | $7.08M | −$4.42M |
| Josh Anderson | 2019–20 | R | 26 | 26 | 0.57 | 0.14 | 0.43 | $5.50M | $0.72M | −$4.78M |

These examples are intentionally presented as individual model outputs rather than rankings.

A large positive or negative gap can reflect both the information captured by the model and the information that the model does not capture.

---

# Visual Results

### Predicted vs. Observed AAV

![Predicted vs Actual AAV](outputs/figures/predicted_vs_actual_aav.png)

This visualization compares model-implied salaries with observed contract values.

### Distribution of Value Gaps

![Value Gap Distribution](outputs/figures/value_gap_distribution.png)

The distribution shows how far model-implied compensation differs from observed AAV across the valuation sample.

### Value Gap by Position

![Value Gap by Position](outputs/figures/value_gap_by_position.png)

This provides a descriptive view of valuation differences across forward and defense groups.

### Offensive Production and Salary

![Points per 60 vs AAV](outputs/figures/points_per_60_vs_aav.png)

This figure shows the descriptive relationship between offensive efficiency and observed salary.

---

# Interpretation

The results show that measurable offensive performance contains substantial information about historical NHL compensation.

However, the model does not explain the entire salary-setting process.

A player's observed contract can also reflect:

- Free-agent status
- Contract timing
- Team salary-cap constraints
- Negotiating leverage
- Contract term
- Position scarcity
- Leadership and reputation
- Playoff performance
- No-trade or trade protection
- Team-specific needs
- Market conditions

These variables are not fully represented in the current feature set.

The valuation model should therefore be interpreted as an estimate of **model-implied market compensation conditional on the available performance variables**, not as an objective estimate of a player's intrinsic value.

---

# Limitations and Model Risk

### 1. Historical sample

The raw contract source contains 588 contracts, while the final valuation dataset contains 467 player-season observations after matching and the GP ≥ 20 rule.

The sample therefore represents only a subset of NHL contracts.

### 2. Skater-only data

The project does not model goaltenders.

### 3. Limited feature set

The current salary model uses:

- Age
- Position
- Games played
- Total minutes
- Points/60
- Goals/60
- Assists/60

It does not explicitly include team context, special-teams usage, contract timing, free-agent status, injuries beyond games played, defensive impact, playoff performance, or contract protections.

### 4. Model-implied values are not objective market values

A model can identify statistical differences between predicted and observed compensation without establishing why those differences exist.

A positive value gap does not necessarily mean a player should have received a higher salary.

### 5. Unconstrained salary predictions

The Ridge salary model is unconstrained. As a result, it can theoretically produce negative predicted salary-cap percentages.

This is a model limitation and reinforces that predicted salaries should be interpreted as model outputs rather than literal contract recommendations.

### 6. Historical rather than current market analysis

The results are based on historical NHL contracts and should not be interpreted as forecasts of the 2026 NHL salary market.

### 7. No causal interpretation

The analysis measures predictive relationships and model error.

It does not establish that a particular performance variable causes a specific salary outcome.

---

# Reproducibility

Clone the repository:

```bash
git clone https://github.com/jcollard12/nhl-player-valuation.git
cd nhl-player-valuation
```

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the complete pipeline:

```bash
.venv/bin/python run_pipeline.py
```

The pipeline produces the processed valuation dataset, model comparison tables, salary predictions, player valuation results, and visualizations.

Run the tests:

```bash
.venv/bin/python -m pytest -q
```

Current test status:

```text
2 passed
```

---

# Project Structure

```text
nhl-player-valuation/
│
├── data/
│   ├── raw/
│   │   ├── nhl_contracts_588.csv
│   │   ├── nhl_salary_cap.csv
│   │   ├── player_birthdates.csv
│   │   └── nhl_skater_stats_YYYY-YYYY.csv
│   │
│   └── processed/
│       └── contract_valuation_dataset.csv
│
├── outputs/
│   ├── figures/
│   ├── results/
│   │   └── player_model_valuation.csv
│   ├── model_metrics.json
│   ├── performance_model_comparison.csv
│   ├── salary_model_comparison.csv
│   └── salary_valuation_all.csv
│
├── src/
│   ├── analysis.py
│   ├── features.py
│   ├── matching.py
│   ├── pipeline.py
│   ├── results.py
│   └── visualizations.py
│
├── run_pipeline.py
├── MODEL_CARD.md
├── README.md
└── requirements.txt
```

---

# Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Pytest
- Git / GitHub

---

# Conclusion

This project demonstrates how predictive modeling can be used to study the relationship between NHL player performance and market compensation.

The framework combines:

- Historical player performance data
- Contract matching
- Feature engineering
- Salary-cap normalization
- Multiple regression models
- Walk-forward validation
- Model-implied salary estimation
- Model error analysis

The results show that player performance contains meaningful information about historical salary outcomes, while also demonstrating the limits of a performance-only valuation framework.

The main takeaway is not that the model determines what a player "should" earn. Instead, it provides a reproducible quantitative framework for comparing **observed market compensation with model-implied compensation** and analyzing where the model's assumptions and limitations become important.

---

## Author

**Jérôme Collard**

NHL player contract valuation project combining machine learning, statistical analysis, and financial/actuarial modeling concepts.
