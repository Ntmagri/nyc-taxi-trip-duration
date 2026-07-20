# NYC Taxi Trip Duration Prediction (Featuretools + Gradient Boosting)

**MIT Data Science Certificate — Case Study 6.1**

## Overview

Predicts how long a taxi trip in New York City will take
(`trip_duration`, in seconds), using **Featuretools** for automated
feature engineering (Deep Feature Synthesis) and a **Gradient
Boosting Regressor** for the actual prediction. The case study builds
up the feature set in three stages to show how each addition affects
model performance — going from a single feature to over 70.

Dataset: ~10,000 NYC taxi trips with pickup/dropoff timestamps,
coordinates, neighborhoods, passenger count, distance, and payment
type.

## What changed from the original notebook

The original notebook ran in **Google Colab** and used Colab's
`pydrive2` + OAuth flow to pull the dataset files (a CSV of pickup
neighborhoods, a CSV of dropoff neighborhoods, a pickle file of trips,
and a `utils.py` helper module) from Google Drive. That flow only
works inside Colab.

This version replaces that with **`gdown`**, run once via
`download_data.py`, to pull the same public files directly by ID — no
Google sign-in, no Colab required. `utils.py` (the helper module with
`load_nyc_taxi_data`, `preview`, `get_train_test_fm`,
`compute_features`, and `feature_importances`) is downloaded as-is,
since it's a course-provided helper file, not something to
reimplement.

## Project structure

```
nyc-taxi-featuretools/
├── download_data.py   # downloads trips.pkl, both neighborhood CSVs, and utils.py
├── main.py             # runs the full 3-stage feature engineering + modeling pipeline
├── requirements.txt
├── data/               # (created at runtime, currently unused -- utils.py/data land in project root)
├── utils.py            # downloaded, not included in this zip -- see note below
└── README.md
```

**Note:** `utils.py` and the data files (`trips.pkl`,
`pickup_neighborhoods.csv`, `dropoff_neighborhoods.csv`) aren't
included in this zip since they're pulled fresh by
`download_data.py`. Run that script first.

## Requirements

- Python 3.9+
- Internet access (first run only, to download data + `utils.py`)

## Setup & run

```bash
cd nyc-taxi-featuretools
python3 -m venv venv
source venv/bin/activate       # on Windows: venv\Scripts\activate
pip install -r requirements.txt

python download_data.py        # one-time: downloads data + utils.py
python main.py                  # runs the full pipeline
```

## Pipeline stages (what `main.py` does)

1. **Load & explore**: loads the trips data, previews it, and saves a
   histogram of trip duration.
2. **Model 1** — minimal features: just `IS_WEEKEND` on pickup/dropoff
   timestamps, plus the trip's own raw columns (distance, passenger
   count, vendor, payment type). **R² ≈ 0.756**
3. **Model 2** — richer datetime features: minute, hour, day, week,
   month, weekday, and is_weekend for both pickup and dropoff.
   **R² ≈ 0.808**
4. **Model 3** — adds aggregation primitives (count, sum, mean,
   median, std, max, min) computed per pickup/dropoff neighborhood
   (e.g. "average trip distance from this pickup neighborhood").
   **R² ≈ 0.800** (roughly on par with Model 2 in this run — automated
   feature engineering doesn't always guarantee improvement once
   you're adding noisier, more granular aggregates)
5. **Evaluate predictions**: generates predictions on the test set,
   undoes the log transform, and plots the predicted-duration
   histogram.
6. **Feature importances**: prints the top 25 features by importance
   from the final model.

## Write-up (translated from the original case study answers)

### Question 1: Data analysis
The dataset contains 10,000 recorded trips. Trip duration is
right-skewed: most trips are under 1000 seconds (about 16.5 minutes),
with the most common range being 400–600 seconds (6.5–10 minutes).
Very few trips exceed 3000 seconds (50 minutes) — these look like
outliers or exceptional trips, likely driven by destination/route,
and they can pull the mean upward.

### Question 2: First model
Features added: `vendor_id`, `passenger_count`, `trip_distance`,
`payment_type`, `IS_WEEKEND` (pickup & dropoff), and pickup/dropoff
neighborhood coordinates. These likely helped because they capture
direct drivers of trip duration (distance, passenger count),
geospatial patterns (congested areas, faster routes via
coordinates), and temporal context (weekday vs. weekend traffic
patterns).

### Question 3: Second model
Added minute, hour, day, week, month, and weekday for both pickup and
dropoff. Score improved from R² = 0.756 (Model 1) to R² = 0.808
(Model 2). These features capture finer-grained temporal patterns —
hour and weekday together are especially useful for traffic patterns,
while month and week can capture seasonal trends.

### Question 4: Model predictions
With a score around 0.80, the model captures the overall pattern
well, with predicted durations roughly matching the real distribution,
though there's still room for improvement. Possible next steps:
richer temporal features (holidays, special events affecting demand),
neighborhood clustering to capture regional effects, interaction
terms (e.g. hour × location), outlier handling, and trying other model
types to improve generalization.

### Question 5: Feature importance
`trip_distance` dominates by far (importance ≈ 0.867) — makes sense,
since distance directly drives duration. `dropoff_neighborhood`
longitude and pickup `HOUR` follow, also expected (location affects
route/congestion, hour affects traffic/demand). Other geospatial and
temporal features contribute at smaller scales. Interestingly, some
aggregated statistics (e.g. median trip distance per pickup
neighborhood) still carry small but nonzero importance, suggesting
subtle patterns beyond the obvious top features.

## Source

- Dataset: NYC taxi trip records (subset), pickup/dropoff neighborhoods
- Libraries: Featuretools (automated feature engineering), scikit-learn
  (Gradient Boosting Regressor)
