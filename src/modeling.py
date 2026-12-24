"""
This file contains functions used to build, tune, and test the models: logistic regression,
random forest, and xgboost. These functions are used by notebook 8.

All models go through the same functions, so they are trained and tested in the same
way and can be compared fairly.
"""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import sklearn
import xgboost

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# Origin is left out on purpose: models must work for airports they have not seen before
CATEGORICAL = ["Reporting_Airline", "Dest", "Month", "DayOfWeek", "departure_hour"]
NUMERIC = ["Distance"]
WEATHER = ["temperature", "dew_point_temperature", "wind_speed", "visibility"]
METRICS = ["average_precision", "roc_auc", "log_loss"]

def make_model(family, with_weather=False):
    """
    Builds the preparation steps and one of the three models.
    Categorical features are one-hot encoded and numerical features are scaled.
    For weather, missing values are filled with the median of the training data. 

    Inputs are the model family and whether weather is used.
    Returns the model and the columns it uses.
    """
    numeric = NUMERIC + WEATHER if with_weather else NUMERIC

    # Fill missing weather with the training median and tell the model that it was missing.
    numeric_preparation = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()) if with_weather else StandardScaler()

    # A new airport can have airlines or destinations that are not in the training data
    preprocessing = ColumnTransformer([("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                                       ("numeric", numeric_preparation, numeric)])

    if family == "logistic":
        estimator = LogisticRegression(max_iter=1000)
    elif family == "forest":
        estimator = RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=50,
            max_samples=0.3,
            n_jobs=-1,
            random_state=42,
        )
    elif family == "xgboost":
        estimator = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=4,
            random_state=42,
        )

    else:
        raise ValueError(f"Unknown model family: {family}")

    return make_pipeline(preprocessing, estimator), CATEGORICAL + numeric

# The first three candidates of each model were in the first experiment. There, the
# tree-based models always chose the last setting, so their grids were too small.
# The candidates after that were added for the resit.
CANDIDATES = {
    "logistic": [
        {"logisticregression__C": 0.1},
        {"logisticregression__C": 1.0},
        {"logisticregression__C": 10.0},
        # New candidates for resit
        {"logisticregression__C": 0.01},
        {"logisticregression__C": 0.001},
    ],
    "forest": [
        {"randomforestclassifier__max_depth": 10,
         "randomforestclassifier__min_samples_leaf": 100},
        {"randomforestclassifier__max_depth": 16,
         "randomforestclassifier__min_samples_leaf": 50},
        {"randomforestclassifier__max_depth": 24,
         "randomforestclassifier__min_samples_leaf": 20},
        #  new candidates for resit
        {"randomforestclassifier__max_depth": 32,
         "randomforestclassifier__min_samples_leaf": 10},
        {"randomforestclassifier__max_depth": 40,
         "randomforestclassifier__min_samples_leaf": 5},
    ],
    "xgboost": [
        {"xgbclassifier__max_depth": 3},
        {"xgbclassifier__max_depth": 4},
        {"xgbclassifier__max_depth": 6},
        # new candidates for resit
        {"xgbclassifier__max_depth": 8},
        {"xgbclassifier__max_depth": 10},
        {"xgbclassifier__max_depth": 12},
        {"xgbclassifier__max_depth": 6, "xgbclassifier__n_estimators": 600},
        {"xgbclassifier__max_depth": 6, "xgbclassifier__n_estimators": 1200},
    ],
}

def evaluate_airports(data, estimator, columns, test_airport):
    """
    Trains a model on eight airports (January-September) and validates on the ninth (October-December),
    once for each of the nine airports that are not the test airport.
    Uses 2024 data only.

    Inputs are the data, estimator (the model), the columns, and test airport.
    Returns a dataframe with the number of flights, delay rate, average precision,
    ROC-AUC, and logistic loss for each validation airport.
    """
    assert data["FlightDate"].dt.year.eq(2024).all()
    assert data["Origin"].nunique() == 10
    assert test_airport in set(data["Origin"])

    development = data.loc[data["Origin"].ne(test_airport)]
    scores = []

    for airport in sorted(development["Origin"].unique()):
        # Train on Jan - Sep and validate on Oct - Dec. This is like predicting the future.
        # Downside is that the settings are chosen on autumn/early winter only.
        source = development.loc[development["Origin"].ne(airport) & development["FlightDate"].lt("2024-10-01")]
        target = development.loc[development["Origin"].eq(airport) & development["FlightDate"].ge("2024-10-01")]

        assert len(source) > 0 and len(target) > 0
        # 10 airports minus the test and validation airports
        assert source["Origin"].nunique() == 8
        assert set(source["Origin"]).isdisjoint(target["Origin"])
        assert source["FlightDate"].max() < target["FlightDate"].min()

        model = clone(estimator)
        model.fit(source[columns], source["DepDel15"].astype(int))

        actual = target["DepDel15"].astype(int)
        probability = model.predict_proba(target[columns])[:, 1]

        scores.append({
            "test_airport": test_airport,
            "validation_airport": airport,
            "flights": len(target),
            "delay_rate": actual.mean(),
            "average_precision": average_precision_score(actual, probability),
            "roc_auc": roc_auc_score(actual, probability),
            "log_loss": log_loss(actual, probability),
        })

        print(f"{test_airport} held out - {airport} validated", flush=True)

    return pd.DataFrame(scores)

def file_hash(path):
    """
    Makes a fingerprint of a file. If the file changes, the fingerprint changes too,
    so old results are not reused by accident.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def tune_airport(data, test_airport, output_dir, data_hash, families=None, first_candidate=0):
    """
    Scores every setting of all three models for one test airport, with and without weather.
    It saves each result, so an interrupted run can continue.

    Changes made for resit: 
    - With families only those models are scored.
    - With first_candidate, the settings before that number are skipped, since their scores already exist from the first experiment

    Inputs are the data, test airport, output dir, and the data hash.
    Returns a dataframe with all scores.
    """
    output_dir = Path(output_dir) / test_airport
    output_dir.mkdir(parents=True, exist_ok=True)

    context = {
        "data": data_hash,
        # If this file changes, old results are not reused
        "code": file_hash(__file__),
        "versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }
    expected_airports = set(data["Origin"]) - {test_airport}
    parts = []

    for family, candidates in CANDIDATES.items():
        if families is not None and family not in families:
            continue

        for with_weather in [False, True]:
            variant = "weather" if with_weather else "flight_only"

            for candidate_id, settings in enumerate(candidates):
                # Skip settings that were already scored in the first tuning run/experiment
                if candidate_id < first_candidate:
                    continue

                estimator, columns = make_model(family, with_weather)
                estimator.set_params(**settings)

                signature = {
                    **context,
                    "test_airport": test_airport,
                    "family": family,
                    "variant": variant,
                    "candidate_id": candidate_id,
                    "settings": settings,
                    "columns": columns,
                }
                fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]

                name = f"{family}_{variant}_{candidate_id}_{fingerprint}"
                checkpoint = output_dir / f"{name}.csv"

                if checkpoint.exists():
                    scores = pd.read_csv(checkpoint)
                    print(f"Loaded: {name}", flush=True)
                else:
                    print(f"Running: {name}", flush=True)
                    scores = evaluate_airports(data, estimator, columns, test_airport)
                    scores = scores.assign(
                        family=family,
                        variant=variant,
                        candidate_id=candidate_id,
                        settings=json.dumps(settings, sort_keys=True)
                    )

                    # Write to a temp file first, so an interruption never leaves half a result and final files only contain full results
                    temporary = checkpoint.with_suffix(".tmp")
                    scores.to_csv(temporary, index=False)
                    temporary.replace(checkpoint)

                    checkpoint.with_suffix(".json").write_text(json.dumps(signature, indent=2), encoding="utf-8")

                assert len(scores) == 9
                assert set(scores["validation_airport"]) == expected_airports
                assert scores["test_airport"].eq(test_airport).all()
                assert scores["family"].eq(family).all()
                assert scores["variant"].eq(variant).all()
                assert scores["candidate_id"].eq(candidate_id).all()
                assert np.isfinite(scores[METRICS].to_numpy()).all()

                parts.append(scores)

    return pd.concat(parts, ignore_index=True)

def fit_predict_pair(data, test_data, selection, output_dir):
    """
    Trains both the unseen (without the test airport) and reference model
    (with the test airport) on 2024 data. Predicts the test airport's 2025
    flights. Also adds the constant baseline.

    Inputs are the 2024 and 2025 data, the selected settings, and the output dir
    Saves and returns the predictions.
    """
    airport = selection["test_airport"]
    family = selection["family"]
    with_weather = selection["variant"] == "weather"
    settings = json.loads(selection["settings"])

    target = test_data.loc[test_data["Origin"].eq(airport)]
    unseen_train = data.loc[data["Origin"].ne(airport)]

    predictions = target[["FlightDate", "Origin", "DepDel15"]].copy()
    predictions["test_row_id"] = target.index
    # Calculated without the test airport, so the baseline knows nothing about it either
    predictions["constant"] = unseen_train["DepDel15"].mean()

    # Both models use the same settings, so the difference only comes from the training data
    for name, training in [
        ("unseen", unseen_train),
        ("reference", data),
    ]:
        model, columns = make_model(family, with_weather)
        model.set_params(**settings)

        model.fit(training[columns], training["DepDel15"].astype(int))
        predictions[name] = model.predict_proba(target[columns])[:, 1]

        print(f"{airport}: {family} {name} fitted", flush=True)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{airport}_{family}_{selection['variant']}.csv.gz"
    predictions.to_csv(output_dir / filename, index=False)

    return predictions

def run_final_pair(data, test_data, selection, output_dir, data_hash, test_data_hash):
    """
    Loads the saved predictions if the data, code, settings, and package versions
    are unchanged. Otherwise calls fit_predict_pair. 
    In both cases it checks that the predictions belong to the correct flights and 
    are valid probabilities (between 0 and 1).

    Inputs are the 2024 and 2025 data, the selected settings, the output dir,
    and the fingerprints of both data files.
    Returns the path to the predictions file.
    """
    signature = {
        "training_data": data_hash,
        "test_data": test_data_hash,
        "code": file_hash(__file__),
        "airport": selection["test_airport"],
        "family": selection["family"],
        "variant": selection["variant"],
        "settings": json.loads(selection["settings"]),
        "versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }

    fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]

    folder = Path(output_dir) / fingerprint
    filename = f"{selection['test_airport']}_{selection['family']}_{selection['variant']}.csv.gz"
    checkpoint = folder / filename
    marker = folder / "complete.json"

    if checkpoint.exists() and marker.exists():
        predictions = pd.read_csv(checkpoint, parse_dates=["FlightDate"])
        print(f"Loaded: {filename}", flush=True)
    else:
        predictions = fit_predict_pair(data, test_data, selection, folder)

    target = test_data.loc[test_data["Origin"].eq(selection["test_airport"])]

    assert len(predictions) == len(target)
    assert predictions["test_row_id"].is_unique
    assert np.array_equal(predictions["test_row_id"], target.index)
    assert np.array_equal(predictions["DepDel15"], target["DepDel15"])

    probabilities = predictions[["constant", "unseen", "reference"]]
    assert np.isfinite(probabilities.to_numpy()).all()
    assert probabilities.ge(0).all().all()
    assert probabilities.le(1).all().all()

    marker.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    return checkpoint