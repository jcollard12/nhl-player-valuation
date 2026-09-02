import unittest

import pandas as pd

from src.matching import match_contracts, normalize_name


class MatchingTests(unittest.TestCase):
    def test_normalize_name_removes_accents_and_punctuation(self):
        self.assertEqual(normalize_name("Jean-Luc O'Reilly"), "jean luc oreilly")


    def test_stat_line_matching_handles_surname_only_contract_name(self):
        contracts = pd.DataFrame([{"playerName": "Crosby", "position": "C", "age": 28, "performance_season": "2015-2016", "GP": 80, "G": 36, "A": 49, "P": 85, "TOI/G": 20.0}])
        stats = pd.DataFrame([{"playerId": 1, "skaterFullName": "Sidney Crosby", "positionCode": "C", "season": "2015-2016", "gamesPlayed": 80, "goals": 36, "assists": 49, "points": 85, "timeOnIcePerGame": 1200}])
        births = pd.DataFrame([{"playerId": 1, "birthDate": "1987-08-07"}])
        result = match_contracts(contracts, stats, births)
        self.assertEqual(len(result.clean_matches), 1)
        self.assertEqual(result.clean_matches.iloc[0]["skaterFullName"], "Sidney Crosby")
