"""
Case Study 6.1: NYC Taxi Trip Duration Prediction (with Featuretools)
=======================================================================

Predicts taxi trip duration in New York City using automated feature
engineering (Featuretools' Deep Feature Synthesis) combined with a
Gradient Boosting model. The case study builds up the feature set in
three stages to show how each addition affects model performance:

1. A single transform primitive (IS_WEEKEND)
2. A richer set of datetime transform primitives (minute, hour, day,
   week, month, weekday, is_weekend)
3. Adding aggregation primitives (count, sum, mean, median, std, max,
   min) computed over each pickup/dropoff neighborhood's trips

Run with:
    python download_data.py   # only needed once
    python main.py

Requires `utils.py` (downloaded alongside the data) which provides:
load_nyc_taxi_data, preview, get_train_test_fm, compute_features,
feature_importances. That file is part of the course materials and is
downloaded as-is rather than reimplemented here.
"""

import featuretools as ft
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from featuretools.primitives import (
    Count,
    Day,
    Hour,
    IsWeekend,
    Max,
    Mean,
    Median,
    Min,
    Minute,
    Month,
    Std,
    Sum,
    Week,
    Weekday,
)
from sklearn.ensemble import GradientBoostingRegressor

import utils
from utils import feature_importances, load_nyc_taxi_data, preview

TRAIN_TEST_SPLIT = 0.75


def load_and_explore_data():
    print("Loading NYC taxi trip data...")
    trips, pickup_neighborhoods, dropoff_neighborhoods = load_nyc_taxi_data()
    print(preview(trips, 10))
    print(f"\nNumber of trips in the dataset: {trips.shape[0]}")

    fig, ax = plt.subplots()
    trips.trip_duration.hist(ax=ax)
    ax.set_xlabel("Trip duration [s]")
    ax.set_ylabel("Number of trips")
    fig.suptitle("Trip duration distribution")
    fig.savefig("output_01_trip_duration_hist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved trip duration histogram to output_01_trip_duration_hist.png")

    return trips, pickup_neighborhoods, dropoff_neighborhoods


def build_entityset(trips, pickup_neighborhoods, dropoff_neighborhoods):
    pickup_neighborhoods = pickup_neighborhoods.dropna(subset="neighborhood_id")
    dropoff_neighborhoods = dropoff_neighborhoods.dropna(subset="neighborhood_id")

    es = ft.EntitySet(id="nyc_taxi")
    es = es.add_dataframe(
        dataframe_name="trips",
        dataframe=trips,
        index="id",
        time_index="pickup_datetime",
    )
    es = es.add_dataframe(
        dataframe_name="pickup_neighborhoods",
        dataframe=pickup_neighborhoods,
        index="neighborhood_id",
    )
    es = es.add_dataframe(
        dataframe_name="dropoff_neighborhoods",
        dataframe=dropoff_neighborhoods,
        index="neighborhood_id",
    )
    es = es.add_relationship("pickup_neighborhoods", "neighborhood_id", "trips", "pickup_neighborhood")
    es = es.add_relationship("dropoff_neighborhoods", "neighborhood_id", "trips", "dropoff_neighborhood")
    return es


def build_features_and_matrix(es, trans_primitives, agg_primitives, label):
    print(f"\n[{label}] Building features (trans={[p.name for p in trans_primitives]}, "
          f"agg={[p.name for p in agg_primitives]})...")
    features = ft.dfs(
        entityset=es,
        target_dataframe_name="trips",
        trans_primitives=trans_primitives,
        agg_primitives=agg_primitives,
        ignore_columns={
            "trips": [
                "pickup_latitude",
                "pickup_longitude",
                "dropoff_latitude",
                "dropoff_longitude",
                "trip_duration",
            ]
        },
        features_only=True,
    )
    print(f"[{label}] Number of features: {len(features)}")

    feature_matrix = ft.calculate_feature_matrix(features=features, entityset=es)
    return features, feature_matrix

def train_and_evaluate(feature_matrix, trips, label):
    X_train, y_train, X_test, y_test = utils.get_train_test_fm(feature_matrix, trips, TRAIN_TEST_SPLIT)
    y_train = np.log(y_train + 1)
    y_test = np.log(y_test + 1)

    model = GradientBoostingRegressor(verbose=True)
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    print(f"[{label}] R^2 on test set: {score}")

    return model, X_train, y_train, X_test, y_test, score


def main():
    trips, pickup_neighborhoods, dropoff_neighborhoods = load_and_explore_data()
    es = build_entityset(trips, pickup_neighborhoods, dropoff_neighborhoods)

    # -----------------------------------------------------------------
    # Model 1: minimal transform primitives (IS_WEEKEND only)
    # -----------------------------------------------------------------
    _, fm1 = build_features_and_matrix(
        es, trans_primitives=[IsWeekend], agg_primitives=[], label="Model 1"
    )
    _, _, _, _, _, score1 = train_and_evaluate(fm1, trips, "Model 1")

    # -----------------------------------------------------------------
    # Model 2: richer datetime transform primitives
    # -----------------------------------------------------------------
    trans_primitives_2 = [Minute, Hour, Day, Week, Month, Weekday, IsWeekend]
    _, fm2 = build_features_and_matrix(
        es, trans_primitives=trans_primitives_2, agg_primitives=[], label="Model 2"
    )
    _, _, _, _, _, score2 = train_and_evaluate(fm2, trips, "Model 2")

    # -----------------------------------------------------------------
    # Model 3: add aggregation primitives over neighborhoods
    # -----------------------------------------------------------------
    agg_primitives_3 = [Count, Sum, Mean, Median, Std, Max, Min]
    features3, fm3 = build_features_and_matrix(
        es,
        trans_primitives=trans_primitives_2,
        agg_primitives=agg_primitives_3,
        label="Model 3",
    )
    model3, X_train3, y_train3, X_test3, y_test3, score3 = train_and_evaluate(fm3, trips, "Model 3")

    # -----------------------------------------------------------------
    # Evaluate final model's predictions
    # -----------------------------------------------------------------
    y_pred = model3.predict(X_test3)
    y_pred = np.exp(y_pred) - 1  # undo the log(y + 1) transform used during training

    print("\nFirst 5 predictions (seconds):", y_pred[:5])

    fig, ax = plt.subplots()
    ax.hist(y_pred)
    ax.set_xlabel("Predicted trip duration [s]")
    ax.set_ylabel("Number of trips")
    fig.suptitle("Predicted trip duration distribution")
    fig.savefig("output_02_predicted_duration_hist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved prediction histogram to output_02_predicted_duration_hist.png")

    # -----------------------------------------------------------------
    # Feature importances
    # -----------------------------------------------------------------
    print("\nTop feature importances:")
    feature_importances(model3, fm3.columns, n=25)

    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------
    print("\n=== Summary ===")
    print(f"Model 1 (IS_WEEKEND only):                       R^2 = {score1:.4f}")
    print(f"Model 2 (+ minute/hour/day/week/month/weekday):  R^2 = {score2:.4f}")
    print(f"Model 3 (+ neighborhood aggregation primitives):  R^2 = {score3:.4f}")


if __name__ == "__main__":
    main()
