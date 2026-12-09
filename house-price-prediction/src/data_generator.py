"""Generate synthetic housing data (used when no real dataset is available)."""

import numpy as np
import pandas as pd

from src import config


def generate_house_data(n_rows: int = config.N_ROWS,
                        seed: int = config.RANDOM_STATE,
                        nonlinear: bool = config.NONLINEAR_DATA) -> pd.DataFrame:
    """Create a DataFrame of fake houses whose price follows a hidden rule + noise.

    nonlinear=False : price is a plain linear sum of the features (original version).
    nonlinear=True  : price has effects that real housing markets show -
                        * diminishing returns on area (area ** 0.85)
                        * a better location makes each sq ft worth more (area x location)
                        * older houses with more rooms lose more value (age x rooms)
    """
    rng = np.random.default_rng(seed)

    area = rng.integers(500, 4000, n_rows)            # square feet
    bedrooms = rng.integers(1, 6, n_rows)             # 1-5
    bathrooms = np.clip(bedrooms - rng.integers(0, 2, n_rows), 1, None)
    age = rng.integers(0, 40, n_rows)                 # years
    location_score = rng.integers(1, 11, n_rows)      # 1-10
    parking = rng.integers(0, 3, n_rows)              # 0-2 spots
    noise = rng.normal(0, 300_000, n_rows)

    if nonlinear:
        total_rooms = bedrooms + bathrooms
        price = (
            (area ** 0.85) * (6_500 + 2_000 * location_score)
            + bedrooms * 150_000
            + bathrooms * 150_000
            + parking * 100_000
            - age * 15_000
            - age * total_rooms * 8_000
            + noise
        )
    else:
        price = (
            area * 3500
            + bedrooms * 200_000
            + bathrooms * 150_000
            + location_score * 400_000
            + parking * 100_000
            - age * 30_000
            + noise
        )
    price = np.clip(price, 500_000, None).round(0)

    return pd.DataFrame(
        {
            "area_sqft": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age_years": age,
            "location_score": location_score,
            "parking": parking,
            "price": price,
        }
    )