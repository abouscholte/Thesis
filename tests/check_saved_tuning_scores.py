"""
Test file that checks whether changes made in modeling.py affected the models.

After tuning the models in notebook 08, modeling.py was changed to a newer
version. This file trains three models again with the current version (one per
model type) and compares their average precision with the scores saved during
the original tuning.

Output:
logistic flight_only: new=0.2567207061 saved=0.2567207061 diff=5.6e-17
forest weather: new=0.2626308111 saved=0.2626308111 diff=0.0e+00
xgboost weather: new=0.2664099057 saved=0.2664099057 diff=0.0e+00
Passed

The scores are the same, so the changes did not affect these three models.
This is a spot check: it covers 3 of the 1,620 saved scores (ATL held out,
validated on CLT) and only tests make_model. The reproduction check in notebook
08 tests evaluate_airports.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.modeling as modeling

data = pd.read_csv(ROOT / "data/processed/flights_weather_2024_top10.csv.gz",
                   dtype={"CRSDepTime": "string"}, parse_dates=["FlightDate"])
data["departure_hour"] = data["CRSDepTime"].astype(int) // 100


def check(test_airport, family, variant, candidate_id, val_airport):
    saved = pd.read_csv(ROOT / "outputs/final_evaluation/tuning" / test_airport / "all_scores.csv")
    row = saved.query("family == @family and variant == @variant and "
                      "candidate_id == @candidate_id and validation_airport == @val_airport").iloc[0]
    model, columns = modeling.make_model(family, with_weather=(variant == "weather"))
    model.set_params(**json.loads(row["settings"]))

    development = data[data["Origin"].ne(test_airport)]
    train = development[development["Origin"].ne(val_airport) & development["FlightDate"].lt("2024-10-01")]
    val = development[development["Origin"].eq(val_airport) & development["FlightDate"].ge("2024-10-01")]

    model.fit(train[columns], train["DepDel15"].astype(int))
    score = average_precision_score(val["DepDel15"].astype(int), model.predict_proba(val[columns])[:, 1])
    difference = score - row["average_precision"]
    print(f"{family} {variant}: new={score:.10f} saved={row['average_precision']:.10f} diff={difference:.1e}")
    assert abs(difference) < 1e-8, "score changed"


check("ATL", "logistic", "flight_only", 0, "CLT")
check("ATL", "forest", "weather", 2, "CLT")
check("ATL", "xgboost", "weather", 2, "CLT")
print("Passed")