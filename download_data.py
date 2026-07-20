"""
download_data.py
=================

Downloads the datasets and helper module needed for Case Study 6.1
(NYC Taxi Trip Duration Prediction with Featuretools):

- pickup_neighborhoods.csv
- dropoff_neighborhoods.csv
- trips.pkl
- utils.py  (helper functions: load_nyc_taxi_data, preview,
             get_train_test_fm, compute_features, feature_importances --
             written by the course, not something to reimplement)

The original notebook used Colab's `pydrive2` + OAuth flow to pull
these files. Outside Colab, `gdown` fetches the same public files
directly by ID -- no Google sign-in needed.

Run with:
    python download_data.py
"""

import os

import gdown

FILES = {
    "dropoff_neighborhoods.csv": "10aXz56ohVOgF2gH4yvmrvTJFY990RHZ1",
    "pickup_neighborhoods.csv": "1zakjpcMUZTKanSeVlPWbYhL85zn5g8zX",
    "trips.pkl": "1D4OJPulDK-Z5l4mgwuI2C1zBr4JRC-Q5",
    "utils.py": "1UbV2z7L5vonCz3KFLywGs4U-p2g5gQwy",
}

DATA_DIR = "."  # utils.py (from the original notebook) expects these files
                 # in the working directory, same as the original Colab setup


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    for filename, file_id in FILES.items():
        dest = os.path.join(DATA_DIR, filename)
        print(f"Downloading {filename}...")
        gdown.download(f"https://drive.google.com/uc?id={file_id}", dest, quiet=False)

    print("\nAll files downloaded successfully!")


if __name__ == "__main__":
    main()
