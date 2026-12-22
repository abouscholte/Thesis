"""
This file checks the bug in cells [13] and [16] of notebook 06. The loops there use the
wrong variable: `columns` (the weather columns) instead of `cols`.

LGA was scored twice with the same training data: once by a cell with the bug
and once by a cell without it ([13] vs [12] for random forest, [16] vs [17] for
XGBoost). This file prints the difference between the two scores.

Output:
                         average_precision  roc_auc  log_loss
model
Random forest                          0.0      0.0       0.0
Random forest + weather                0.0      0.0       0.0
                   average_precision  roc_auc  log_loss
model
XGBoost                          0.0      0.0       0.0
XGBoost + weather                0.0      0.0       0.0

The bug makes no difference for LGA. The code is the same for the other
airports, and each model selects its own columns by name, so it is harmless
there too.
"""

import pandas as pd

folder = "outputs/baseline_pilot/"
pilot = pd.read_csv(folder + "pilot_model_comparison.csv").set_index("model")

for f in ["random_forest_airport_validation.csv", "xgboost_airport_val.csv"]:
    lga = pd.read_csv(folder + f).query("airport == 'LGA'").set_index("model")
    print((lga[["average_precision", "roc_auc", "log_loss"]] - pilot).dropna())