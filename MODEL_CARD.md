# NHL player valuation model card

## What the workflow does

`run_pipeline.py` builds a player-season feature table, matches contracts to
official NHL player IDs, and evaluates two time-aware models:

1. A next-season offensive-rate model (`points_per_60`).
2. A contract valuation model (`cap_pct`).

Both models are random forests with median imputation and one-hot encoded
position.  The performance evaluation holds out 2023-24 player seasons and
their 2024-25 outcomes.  The valuation evaluation trains on contracts tied to
performance seasons before 2019-20 and holds out 2019-20.

## Contract matching policy

Names are normalized (case, punctuation, accents, and hyphens), but a name
does not match a player by substring alone.  Candidates are limited by the
performance season and scored with games, goals, assists, points, time on ice,
per-game rates, position, age, and name similarity.  A match needs both a
close stat line and meaningful name evidence.  The audit CSV retains every
contract and its score; the clean CSV excludes unresolved records and players
whose source age differs by more than two years.

Some 2019-20 contract rows are 82-game prorated.  The matcher compares their
per-game rates, which remain comparable, as an alternative to raw totals.

## Interpretation and limits

The output estimates offensive, performance-based market value, not a complete
NHL contract forecast.  It excludes defense, goaltending, free-agency status,
team cap context, signing timing, and contract protections.  Contract matches
near the score threshold should be reviewed in
`data/raw/contract_player_matches_audit.csv` before using them for decisions.
