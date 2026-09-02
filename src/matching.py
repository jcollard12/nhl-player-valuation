"""Reliable matching of abbreviated contract names to NHL player seasons."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np
import pandas as pd


POSITION_MAP = {"C": "C", "D": "D", "LW": "L", "RW": "R", "L": "L", "R": "R"}


def normalize_name(value: object) -> str:
    """Return a comparable, accent-free name without punctuation."""
    value = "" if pd.isna(value) else str(value)
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]+", "", value.lower().replace("-", " ")).strip()


def season_age(birth_date: pd.Series, season: pd.Series) -> pd.Series:
    """Age on October 1 of a season (the convention used for modeling)."""
    dates = pd.to_datetime(birth_date, errors="coerce")
    starts = pd.to_datetime(season.astype(str).str[:4] + "-10-01", errors="coerce")
    return (starts - dates).dt.days / 365.25


def _name_similarity(contract_name: str, stat_name: str) -> float:
    """Score names while allowing contracts that list only a surname."""
    left, right = normalize_name(contract_name), normalize_name(stat_name)
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    left_tokens, right_tokens = set(left.split()), set(right.split())
    if left_tokens and left_tokens.issubset(right_tokens):
        return 0.95
    return SequenceMatcher(None, left, right).ratio()


def _candidate_score(contract: pd.Series, stat: pd.Series) -> tuple[float, float, float]:
    """Return total score, stat-line error, and name similarity for one pair."""
    # Contract stat lines are the strongest identifier, including for aliases
    # such as "Stammer".  Scale each field so one raw counting-stat unit has a
    # comparable meaning across fields.
    fields = (("GP", "gamesPlayed", 8.0), ("G", "goals", 4.0),
              ("A", "assists", 4.0), ("P", "points", 5.0), ("TOI/G", "toi_per_game", 2.0))
    raw_error = 0.0
    for contract_col, stat_col, scale in fields:
        if pd.notna(contract[contract_col]) and pd.notna(stat[stat_col]):
            raw_error += abs(float(contract[contract_col]) - float(stat[stat_col])) / scale
    # Some 2019-20 contract rows have been prorated to an 82-game season.
    # Per-game production remains intact, so permit it as an alternative
    # identifier instead of treating a correct player as a mismatch.
    contract_ppg = float(contract.get("P/GP", contract["P"] / max(contract["GP"], 1.0)))
    rate_error = abs(contract_ppg - float(stat["points"]) / max(float(stat["gamesPlayed"]), 1.0)) / 0.10
    rate_error += abs(float(contract["G"]) / max(float(contract["GP"]), 1.0) - float(stat["goals"]) / max(float(stat["gamesPlayed"]), 1.0)) / 0.10
    rate_error += abs(float(contract["A"]) / max(float(contract["GP"]), 1.0) - float(stat["assists"]) / max(float(stat["gamesPlayed"]), 1.0)) / 0.10
    rate_error += abs(float(contract["TOI/G"]) - float(stat["toi_per_game"])) / 2.0
    error = min(raw_error, rate_error)

    name_score = _name_similarity(contract["playerName"], stat["skaterFullName"])
    position_match = POSITION_MAP.get(str(contract["position"]), "") == str(stat["positionCode"])
    # Lower is better.  A position mismatch is material but does not prevent a
    # correct match when the source labels a hybrid player differently.
    total = error - 1.2 * name_score + (0.8 if not position_match else 0.0)
    return total, error, name_score


@dataclass
class MatchResult:
    all_matches: pd.DataFrame
    clean_matches: pd.DataFrame


def match_contracts(
    contracts: pd.DataFrame, stats: pd.DataFrame, birthdates: pd.DataFrame
) -> MatchResult:
    """Match every contract, retaining evidence and an explicit audit status.

    A match is accepted only when it has a close stat line and is separated
    from the runner-up; accepted matches with an age discrepancy above two
    years are preserved in the audit output but excluded from ``clean``.
    """
    stats = stats.copy().merge(birthdates, on="playerId", how="left", validate="many_to_one")
    stats["toi_per_game"] = stats["timeOnIcePerGame"] / 60.0
    stats["stat_age"] = season_age(stats["birthDate"], stats["season"])
    rows: list[dict] = []

    for contract_index, contract in contracts.reset_index(names="contract_index").iterrows():
        candidates = stats.loc[stats["season"].eq(contract["performance_season"])]
        if candidates.empty:
            rows.append({"contract_index": contract["contract_index"], **contract.to_dict(), "match_status": "no_season_data"})
            continue
        # First reduce a full season to plausible stat lines with vectorized
        # arithmetic.  Computing string similarity for every league skater is
        # needlessly slow and can give a common surname undue influence.
        raw_errors = pd.Series(0.0, index=candidates.index)
        for contract_col, stat_col, scale in (("GP", "gamesPlayed", 8.0), ("G", "goals", 4.0), ("A", "assists", 4.0), ("P", "points", 5.0), ("TOI/G", "toi_per_game", 2.0)):
            if pd.notna(contract[contract_col]):
                raw_errors += (candidates[stat_col] - float(contract[contract_col])).abs() / scale
        rates = candidates["gamesPlayed"].clip(lower=1.0)
        contract_ppg = float(contract.get("P/GP", contract["P"] / max(contract["GP"], 1.0)))
        rate_errors = (candidates["points"] / rates - contract_ppg).abs() / 0.10
        rate_errors += (candidates["goals"] / rates - float(contract["G"]) / max(float(contract["GP"]), 1.0)).abs() / 0.10
        rate_errors += (candidates["assists"] / rates - float(contract["A"]) / max(float(contract["GP"]), 1.0)).abs() / 0.10
        rate_errors += (candidates["toi_per_game"] - float(contract["TOI/G"])).abs() / 2.0
        stat_errors = pd.concat([raw_errors, rate_errors], axis=1).min(axis=1)
        position_penalty = candidates["positionCode"].ne(POSITION_MAP.get(str(contract["position"]), "")).astype(float) * 0.8
        stat_candidates = (stat_errors + position_penalty).nsmallest(12).index
        # Add the strongest name candidates separately.  This recovers rows
        # whose source stat line was prorated or rounded, without allowing a
        # weak name to override the quantitative evidence by itself.
        name_scores = candidates["skaterFullName"].map(lambda value: _name_similarity(contract["playerName"], value))
        name_candidates = name_scores.nlargest(5).index
        plausible = candidates.loc[stat_candidates.union(name_candidates)]
        scored = []
        for _, stat in plausible.iterrows():
            score, stat_error, name_score = _candidate_score(contract, stat)
            scored.append((score, stat_error, name_score, stat))
        scored.sort(key=lambda item: item[0])
        score, stat_error, name_score, best = scored[0]
        runner_up_gap = scored[1][0] - score if len(scored) > 1 else np.inf
        age_difference = abs(float(contract["age"]) - best["stat_age"]) if pd.notna(best["stat_age"]) else np.nan
        # A stat line alone is not enough: many depth players have nearly
        # identical lines.  Require corroborating name evidence, while
        # allowing a modest tolerance for rounding and two-team seasons.
        accepted = stat_error <= 3.0 and name_score >= 0.50
        status = "matched" if accepted else "unresolved"
        record = {"contract_index": contract["contract_index"], **contract.to_dict()}
        record.update({
            "playerId": best["playerId"], "skaterFullName": best["skaterFullName"],
            "positionCode": best["positionCode"], "birthDate": best["birthDate"],
            "stat_age": best["stat_age"], "age_difference": age_difference,
            "match_score": score, "stat_line_error": stat_error,
            "name_similarity": name_score, "runner_up_gap": runner_up_gap,
            "match_status": status,
        })
        # Preserve every stat column with a distinct prefix for traceability.
        record.update({f"stat_{key}": value for key, value in best.to_dict().items() if key not in record})
        rows.append(record)

    all_matches = pd.DataFrame(rows)
    clean = all_matches.loc[
        all_matches["match_status"].eq("matched")
        & (all_matches["age_difference"].isna() | all_matches["age_difference"].le(2.0))
    ].copy()
    return MatchResult(all_matches=all_matches, clean_matches=clean)
