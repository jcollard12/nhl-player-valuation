"""Run the complete data matching, feature engineering, and model evaluation."""
import json

from src.pipeline import run

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
