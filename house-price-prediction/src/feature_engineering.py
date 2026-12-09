"""Feature engineering: create new, more informative columns from the raw ones."""

import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with the engineered features added.

    New features
    ------------
    log_area          : log transform of area (reduces skew, models diminishing returns)
    rooms_age         : (bedrooms + bathrooms) * age_years   -> interaction feature
    area_x_location   : area_sqft * location_score           -> interaction feature
    area_per_bedroom  : area_sqft / bedrooms                 -> ratio feature
    """
    df = df.copy()

    total_rooms = df["bedrooms"] + df["bathrooms"]

    df["log_area"] = np.log1p(df["area_sqft"])
    df["rooms_age"] = total_rooms * df["age_years"]
    df["area_x_location"] = df["area_sqft"] * df["location_score"]
    df["area_per_bedroom"] = df["area_sqft"] / df["bedrooms"].clip(lower=1)

    return df