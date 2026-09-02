# NHL Player Valuation Using Machine Learning

## Overview

This project develops a machine learning framework to estimate the market value of NHL players based on their on-ice performance.

The main question is:

> **How much should an NHL player be paid based on their performance?**

The project combines NHL player statistics, historical salary-cap data, and NHL contract data to build a two-stage valuation framework:

1. **Performance prediction:** predict a player's offensive performance in the following NHL season.
2. **Salary valuation:** estimate the player's expected share of the NHL salary cap based on performance and translate that value into an estimated Annual Average Value (AAV).

The final model is then used to compare model-implied salaries with actual NHL salaries and identify potential underpaid and overpaid contracts.

---

## Project Goals

The project has four main objectives:

- Measure NHL player offensive performance using rate-based statistics.
- Predict how a player's offensive performance changes from one season to the next.
- Estimate the salary-cap percentage associated with a player's performance.
- Compare predicted player value with actual NHL contract values.

Rather than using raw points alone, the model focuses on **Points/60, Goals/60, Assists/60, age, playing time, and other performance indicators**.

---

# Data

The project uses NHL data covering the **2015-16 through 2024-25 seasons**.

### Player performance data

The player-season datasets contain statistics such as:

- Games played
- Goals
- Assists
- Points
- Even-strength points
- Power-play points
- Shots
- Shooting percentage
- Time on ice
- Position
- Player ID

There are approximately **9,000 player-season observations** across the ten seasons.

### Contract data

A separate dataset contains **588 NHL contracts** used to study the relationship between player performance and salary.

Contract information includes:

- Player name
- Signing date
- Contract start season
- Contract term
- Annual Average Value (AAV)
- Salary-cap percentage
- Contract type
- Salary-cap ceiling for the relevant season

### Salary-cap data

Historical NHL salary-cap ceilings are used to normalize contracts across different seasons.

This is important because a $10 million contract in one NHL season does not represent the same percentage of the team's available cap space as a $10 million contract in another season.

The main salary metric is therefore:

**Cap Percentage = AAV / NHL Salary Cap × 100**

---

# Methodology

The project is structured as a two-stage machine learning system.

```text
NHL Player Statistics
        │
        ▼
Feature Engineering
        │
        ▼
Performance Prediction
        │
        ▼
Expected Future Performance
        │
        ▼
Salary Valuation Model
        │
        ▼
Predicted Cap Percentage
        │
        ▼
Predicted AAV
        │
        ▼
Compare With Actual Salary
```

---

# 1. Feature Engineering

Raw NHL statistics are transformed into features designed to measure offensive efficiency.

## Points per 60 minutes

Points/60 measures how many points a player produces per 60 minutes of ice time.

This helps compare players who receive different amounts of playing time.

The calculation is:

```text
Points/60 = Points ÷ Total Minutes × 60
```

The same approach is used for:

- Goals/60
- Assists/60

### Why use rate statistics?

A player who produces 60 points while playing 1,200 minutes is producing at a different rate than a player who produces 60 points while playing 1,800 minutes.

Rate statistics provide a more meaningful measure of offensive efficiency.

---

# 2. Offensive Score

The project also creates a composite offensive score combining standardized offensive metrics.

The score gives the greatest weight to Points/60:

```text
Offensive Score =
    0.50 × Points/60 z-score
  + 0.25 × Goals/60 z-score
  + 0.25 × Assists/60 z-score
```

This produces a single measure of offensive performance while still preserving information from goals and assists.

### Why standardize the metrics?

Goals/60, Assists/60, and Points/60 operate on different distributions.

Converting them into z-scores puts the variables on a common scale.

A higher offensive score therefore represents stronger offensive production relative to the rest of the player population.

---

# 3. Player Aging

Age is included because NHL performance changes throughout a player's career.

The project creates player age at the beginning of each season using birth dates and season start dates.

An aging curve is also generated to examine how offensive production changes with age.

This provides additional context for the machine learning models and helps identify whether a player's current performance is likely to be sustainable.

---

# 4. Next-Season Performance Prediction

The first machine learning stage predicts a player's performance in the following NHL season.

For each player, the current season is linked to their next available season.

For example:

```text
2019-20 performance
        ↓
predicts
        ↓
2020-21 performance
```

The target variable is:

```text
Next-season Points/60
```

The model uses features such as:

- Age
- Points/60
- Goals/60
- Assists/60
- Offensive score
- Games played
- Total minutes
- Position

This creates a player-season transition dataset.

---

# 5. Performance Model

A Random Forest regression model is used to predict next-season Points/60.

Random Forest was selected because the relationship between age, production, playing time, and future performance is unlikely to be purely linear.

The model captures nonlinear relationships and interactions between player characteristics.

### Performance prediction result

The model achieved an approximate:

**R² ≈ 0.67**

on the final performance dataset.

This means the model explains roughly two-thirds of the variation in next-season Points/60 in the evaluated data.

The result suggests that previous offensive performance and player characteristics contain substantial information about future production, while also leaving meaningful unexplained variation.

---

# 6. Contract Valuation

The second stage connects player performance to salary.

Historical contracts are matched with the player's performance during the season immediately preceding the contract.

For example:

```text
2017-18 performance
        ↓
2018-19 contract
```

This avoids using the player's future performance to explain a contract that was signed before that performance occurred.

The raw source contains **588 historical contracts**. The reproducible matcher
keeps only records with corroborating season, stat-line, and name evidence;
the current clean modeling file contains **488 validated links**. Every source
row, including unresolved records, remains available in the matching audit.

The target variable is the player's salary-cap percentage.

```text
Target Cap % = AAV ÷ Salary Cap × 100
```

Using cap percentage rather than raw AAV allows contracts from different NHL seasons to be compared on the same scale.

---

# 7. Salary Valuation Model

The valuation model learns the historical relationship between player performance and salary-cap percentage.

Relevant inputs include:

- Age
- Points/60
- Goals/60
- Assists/60
- Offensive score
- Games played
- Total minutes
- Position

The model produces an estimated salary-cap percentage.

That percentage is then converted into an estimated AAV:

```text
Predicted AAV =
Predicted Cap Percentage × Salary Cap
```

On the reproducible time-based holdout (2019-20 contract-performance rows),
the valuation model achieved:

**R² = 0.6829; MAE = 0.8565 cap-percentage points**

on the contract dataset.

This indicates a strong relationship between the selected performance variables and historical contract values within the sample.

---

# 8. Model Interpretation

Several simple regression analyses were also used to understand the relationship between individual performance measures and contract value.

### Points/60

```text
Coefficient: 3.8910
Intercept:   0.2749
R²:          0.5228
```

Points/60 alone explains approximately 52% of the variation in salary-cap percentage in the analyzed sample.

### Offensive Score

```text
Coefficient: 4.0675
Intercept:   5.7349
R²:          0.5077
```

The composite offensive score explains approximately 51% of salary-cap percentage variation by itself.

### Total Minutes

```text
Coefficient: 0.0016
Intercept:   9.4684
R²:          0.0330
```

Total minutes alone has substantially less explanatory power.

This supports the idea that **offensive efficiency is more informative for salary valuation than simply measuring how much a player is on the ice.**

---

# 9. Example Valuations

The final model was tested against actual 2024-25 salaries for a sample of high-profile NHL players.

| Player | Predicted AAV | Actual AAV | Difference |
|---|---:|---:|---:|
| Brandon Hagel | $12.47M | $6.50M | -$5.97M |
| Kyle Connor | $11.99M | $7.14M | -$4.84M |
| Nico Hischier | $11.96M | $7.25M | -$4.71M |
| Kirill Kaprizov | $13.17M | $9.00M | -$4.17M |
| Quinn Hughes | $11.92M | $7.85M | -$4.07M |
| Robert Thomas | $12.19M | $8.13M | -$4.06M |
| Nick Suzuki | $11.91M | $7.88M | -$4.04M |
| Jesper Bratt | $11.81M | $7.88M | -$3.93M |
| Leon Draisaitl | $12.35M | $8.50M | -$3.85M |
| Cale Makar | $12.10M | $9.00M | -$3.10M |
| Mitch Marner | $13.53M | $10.90M | -$2.63M |
| Jack Eichel | $12.56M | $10.00M | -$2.56M |
| Sebastian Aho | $12.09M | $9.75M | -$2.34M |
| Nikita Kucherov | $11.76M | $9.50M | -$2.26M |
| David Pastrnak | $12.06M | $11.25M | -$0.81M |
| Connor McDavid | $12.88M | $12.50M | -$0.38M |
| Nathan MacKinnon | $12.49M | $12.60M | +$0.11M |
| Auston Matthews | $12.63M | $13.25M | +$0.62M |

### Interpretation

A negative difference means:

```text
Predicted AAV < Actual AAV
```

A positive difference means:

```text
Predicted AAV > Actual AAV
```

Within this sample, Brandon Hagel has the largest gap between model-implied value and actual AAV, while Auston Matthews has the largest positive difference.

These differences should be interpreted as **model-based valuation gaps**, not definitive evidence that a player is objectively overpaid or underpaid.

---

# Important Findings

Several patterns emerge from the analysis.

### 1. Offensive production is strongly associated with salary

Points/60 and the composite offensive score both have substantially stronger relationships with salary than total playing time.

This suggests that NHL contracts place significant value on offensive efficiency.

### 2. Player age matters

Age is included in both the performance and valuation framework because offensive production changes throughout a player's career.

A player's current production therefore needs to be interpreted alongside their expected career trajectory.

### 3. Salary and performance are not the same thing

The model is designed to estimate value from measurable on-ice performance.

Actual NHL contracts also reflect factors such as:

- Contract timing
- Team salary-cap situation
- Free agency status
- Negotiating leverage
- Leadership
- Reputation
- Playoff performance
- Position scarcity
- Market conditions
- Contract length
- No-trade or trade protection

These factors are not fully captured by the model.

---

# Limitations

The results should be interpreted with several important limitations.

## 1. Contract sample

The raw salary source contains **588 contracts**; after transparent matching
and validation, the current valuation model uses **488 linked contracts**.
The NHL contains many more player contracts.

The sample may not perfectly represent the entire NHL salary distribution.

## 2. Selection bias

The players used for the final salary comparison are primarily established NHL players and high-profile players.

As a result, the model may be less reliable when valuing:

- Depth players
- Rookies
- Players with limited NHL experience
- Defensive specialists
- Players with unusual roles

## 3. Offensive focus

The current framework focuses heavily on offensive production.

Defense, penalty killing, defensive impacts, goaltending, physical play, and other non-offensive contributions are not fully represented.

This is particularly important when evaluating defensemen.

## 4. Contract-specific factors

A player's salary is influenced by much more than performance.

Two players with similar statistics may receive different contracts because of free-agent status, team needs, contract timing, or negotiation dynamics.

## 5. Model calibration

The salary model tends to produce relatively high valuations for elite offensive players.

The comparison sample shows this clearly: many established stars receive model-implied AAVs above their actual contracts.

This suggests the model is better interpreted as an **on-ice performance valuation model** rather than a complete prediction of the NHL contract market.

---

# Project Structure

```text
nhl-player-valuation/
│
├── data/
│   └── raw/
│       ├── nhl_contracts_588.csv
│       ├── nhl_salary_cap.csv
│       ├── player_birthdates.csv
│       └── nhl_skater_stats_YYYY-YYYY.csv
│
├── notebooks/
│   └── 01_data_exploration.ipynb
│
├── src/
│   ├── data.py
│   ├── features.py
│   ├── risk.py
│   ├── valuation.py
│   └── visualization.py
│
├── README.md
└── requirements.txt
```

---

# Installation

Clone the repository:

```bash
git clone https://github.com/jcollard12/nhll-player-valuation.git
cd nhl-player-valuation
```

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it:

### macOS / Linux

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Running the Project

Run the complete reproducible workflow from the repository root:

```bash
.venv/bin/python run_pipeline.py
```

It creates the following generated artifacts:

- `data/raw/contract_player_matches_audit.csv` — every contract, including
  unresolved records and matching evidence.
- `data/raw/contract_player_matches_clean.csv` — validated contract/player
  links suitable for modeling.
- `data/processed/player_season_features.csv` — engineered player-season data.
- `data/processed/contract_valuation_dataset.csv` and
  `data/processed/performance_transitions.csv` — model-ready datasets.
- `outputs/model_metrics.json` — time-based holdout results.

Run the lightweight regression checks with:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

See `MODEL_CARD.md` for the matching policy, validation design, and limits.

The exploratory analysis is contained in:

```text
notebooks/01_data_exploration.ipynb
```

The reusable Python modules are located in:

```text
src/
```

The project can therefore be explored either through the Jupyter notebook or through the Python modules used to build the data and valuation pipeline.

---

# Future Improvements

Several improvements would make the valuation framework more robust.

### Add defensive metrics

Future versions should incorporate defensive performance, such as:

- Expected goals
- Shot suppression
- On-ice expected goals
- Defensive zone impacts
- Penalty killing performance

### Improve position-specific valuation

Centers, wingers, and defensemen contribute differently.

Separate models or position-adjusted features could improve valuation accuracy.

### Add contract context

Additional variables could include:

- RFA vs UFA status
- Contract term
- Signing age
- Previous AAV
- Team cap space
- Contract year
- No-trade protection

### Improve model validation

Future versions should use stronger out-of-sample validation, such as:

- Time-based train/test splits
- Cross-validation
- Out-of-sample salary prediction
- Prediction intervals

This would provide a better estimate of how the model performs on contracts it has never seen.

### Expand the contract dataset

A larger and more representative contract dataset would improve the calibration of the salary model, particularly for middle-six forwards, depth players, young players, and defensemen.

---

# Conclusion

This project demonstrates how machine learning can be used to connect **NHL player performance with salary valuation**.

The framework first predicts future offensive performance and then estimates the salary-cap percentage associated with that performance.

The results show a strong statistical relationship between offensive production and contract value, while also highlighting an important limitation:

> **A player's market value is influenced by more than their statistics.**

The model therefore works best as a quantitative valuation framework that identifies potential differences between **performance-based value and actual market salary**, rather than as a definitive measure of what every NHL player should earn.

---

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- Git / GitHub

---

## Author

**Jerome Collard**

NHL player valuation project using machine learning, statistical analysis, and salary-cap data.
