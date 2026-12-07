"""Lineare Regression der maximalen Rabatttiefe bei einem bestätigten Rabattstart."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from steam_discount.dataset import DEPTH_TARGET


DEPTH_PREDICTION = "expected_discount_if_sale_pct"
RAW_DEPTH_PREDICTION = "raw_expected_discount_if_sale_pct"
COMPARISONS = {
    "linear": DEPTH_PREDICTION,
    "training_median": "training_median_depth_pct",
    "last_confirmed": "last_confirmed_depth_pct",
}


def predict_depth(model, frame):
    raw = model.predict(frame)
    return pd.DataFrame(
        {RAW_DEPTH_PREDICTION: raw, DEPTH_PREDICTION: raw.clip(0, 100)}, index=frame.index,
    )


def depth_metrics(frame):
    target = frame[DEPTH_TARGET]
    return {
        name: {
            "rows": len(frame),
            "mae_pp": float(mean_absolute_error(target, frame[column])) if len(frame) else None,
            "rmse_pp": float(root_mean_squared_error(target, frame[column])) if len(frame) else None,
        }
        for name, column in COMPARISONS.items()
    }


def evaluate_depth(model, frame, training_median):
    predictions = frame[["app_id", "name", "as_of_date", "season_days", DEPTH_TARGET]].join(
        predict_depth(model, frame),
    )
    predictions["training_median_depth_pct"] = training_median
    predictions["last_confirmed_depth_pct"] = frame["last_depth_pct"].where(
        frame["last_depth_pct"].ge(0), training_median,
    )
    predictions["error_pp"] = predictions[DEPTH_PREDICTION] - predictions[DEPTH_TARGET]
    return predictions


def fit_depth(train, validation, test, features, out):
    positive = {block: frame.loc[frame["label"].eq(1)] for block, frame in (
        ("train", train), ("validation", validation), ("test", test),
    )}
    for block, frame in positive.items():
        if frame.empty or frame[DEPTH_TARGET].isna().any():
            raise ValueError(f"Fehlende Rabatttiefen für positive Fenster im Block {block}")

    training = positive["train"]
    training_median = float(training[DEPTH_TARGET].median())
    model = make_pipeline(ColumnTransformer([("numeric", StandardScaler(), features)]), LinearRegression())
    model.fit(training, training[DEPTH_TARGET])

    validation_predictions = evaluate_depth(model, positive["validation"], training_median)
    test_predictions = evaluate_depth(model, positive["test"], training_median)
    known_season = test_predictions["season_days"].gt(0)
    report = {
        "target": DEPTH_TARGET,
        "model": "ordinary_least_squares",
        "positive_rows": {block: len(frame) for block, frame in positive.items()},
        "training_median_pct": training_median,
        "validation_metrics": depth_metrics(validation_predictions),
        "test_metrics": depth_metrics(test_predictions),
        "raw_outside_bounds": {
            block: int((~predictions[RAW_DEPTH_PREDICTION].between(0, 100)).sum())
            for block, predictions in (("validation", validation_predictions), ("test", test_predictions))
        },
        "test_subsets": {
            "known_season": depth_metrics(test_predictions.loc[known_season]),
            "without_known_season": depth_metrics(test_predictions.loc[~known_season]),
        },
    }
    test_predictions.to_csv(out / "depth_test_predictions.csv", index=False)
    return model, report
