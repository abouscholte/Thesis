"""
Scores the model settings that were added for the resit. Faster models (xgboost, logistic regression) go before
random forest.
"""

from pathlib import Path
import pandas as pd
import src.modeling as modeling

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data/processed/flights_weather_2024_top10.csv.gz"
TUNING_DIR = ROOT / "outputs/final_evaluation_v2/tuning"

if __name__ == "__main__":
    data = pd.read_csv(DATA_FILE, dtype={"CRSDepTime": "string"}, parse_dates=["FlightDate"])
    data["departure_hour"] = data["CRSDepTime"].astype(int) // 100
    data_hash = modeling.file_hash(DATA_FILE)

    # The following code was used for the first run, with all three models
    # for family in ["xgboost", "logistic", "forest"]:
    #     for airport in sorted(data["Origin"].unique()):
    #         scores = modeling.tune_airport(data, airport, TUNING_DIR, data_hash, families=[family], first_candidate=3)
    #         scores.to_csv(TUNING_DIR / airport / f"new_scores_{family}.csv", index=False)

    # It was seen that depth 32 beat depth 24 at every airport for random forest,
    # so a second run is done at depth 40. The first run used commit 833b1ae.
    for airport in sorted(data["Origin"].unique()):
        scores = modeling.tune_airport(data, airport, TUNING_DIR, data_hash, families=["forest"], first_candidate=4)
        scores.to_csv(TUNING_DIR / airport / "new_scores_forest_depth40.csv", index=False)

    print("All new settings scored")