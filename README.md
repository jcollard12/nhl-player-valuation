# Which NHL players are worth their salary?

I've been a big hockey fan for a long time, and I wanted to see if the best paid players really earn their big salaries compared to the players who make less. Using their stats, I look at who seems worth their contract, who doesn't, and which contracts give a team the most for its money.

## The idea

A model learns what the league usually pays for a certain stat line. It then estimates a salary for a player, and I compare it to what he actually signed for.

- **Model salary higher than real salary:** good deal for the team, based on these stats.
- **Model salary lower than real salary:** expensive contract, based on these stats.

## Why salary as a % of the cap

The salary cap changes over time, and contracts get bigger when it goes up. $6M under a $71M cap is not the same as $6M under an $81M cap. So the model predicts the share of the cap, then I turn it back into dollars.

## Data

- Skater stats from 2015-16 to 2024-25 and 588 contracts.
- After matching names and stats, and keeping players with at least 20 games, I have 467 observations.
- The contracts are based on performance seasons from 2015-16 to 2019-20, so the newest contracts are not covered.
- The season in my tables is the season of the stats, not the season the salary was paid.

## Method

The model uses age, position, games played, total minutes, ice time per game, and points, goals and assists per 60 minutes. Per 60 stats compare production fairly between players who don't play the same amount.

Each season is predicted using only earlier seasons, so the model never learns from the future. I compared three models and a simple baseline that only knows points per game.

| Model | Average error (points of cap %) | R² |
|---|---:|---:|
| **Gradient Boosting** | **1.18** | **0.66** |
| Ridge | 1.26 | 0.62 |
| Random Forest | 1.27 | 0.62 |
| Points per game only | 1.71 | 0.39 |

Gradient Boosting did best. Adding ice time per game helped a lot. My guess is that coaches play the guys they value more.

![Predicted vs actual salary](outputs/figures/predicted_vs_actual_aav.png)

## Some results

**Most expensive compared to the model**

| Player | Stats season | Real salary | Model salary |
|---|---|---:|---:|
| Erik Karlsson | 2018-19 | $11.50M | $6.32M |
| Josh Anderson | 2019-20 | $5.50M | $1.55M |
| Connor McDavid | 2016-17 | $12.50M | $8.91M |

**Best deals compared to the model**

| Player | Stats season | Real salary | Model salary |
|---|---|---:|---:|
| David Perron | 2017-18 | $4.00M | $8.18M |
| Tyson Barrie | 2019-20 | $3.75M | $6.99M |
| Eric Staal   | 2018-19 | $3.25M | $6.38M |

These need context. McDavid being "expensive" doesn't mean he's overrated: a team pays a 20 year old star for what he will do, and the model only sees one season. Anderson only played 26 games that season. Some players also don't sign for the most money they could get.
## What the model can't see

- Defence, leadership, playoffs and free agent status are not included. Goalies are not in the project.
- I picked the model and features based on the test seasons, so the scores are probably a bit optimistic.
- A big gap doesn't prove a player is overpaid. It can just mean the model is missing something.

## Data sources

| Data | Source |
|---|---|
| Skater stats | NHL Stats API |
| Birth dates | NHL Player API |
| Salary cap | NHL/NHLPA published figures, stored in data/raw/nhl_salary_cap.csv |
| Contracts (588) | Original source not recorded, not independently verified |
| Calculated variables | Produced by this project's Python pipeline |

## Run it

```bash
pip install -r requirements.txt
python run_pipeline.py
python -m src.results
python -m src.visualizations
python -m pytest -q
```

More details in [MODEL_CARD.md](MODEL_CARD.md).
