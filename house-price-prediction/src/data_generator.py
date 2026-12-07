"""Generate synthetic housing data (used when no real dataset is available)."""

import numpy as np
import pandas as pd

from src import config


def generate_house_data(n_rows: int = config.N_ROWS,
                        seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Create a DataFrame of fake houses whose price follows a hidden rule + noise."""
    rng = np.random.default_rng(seed)

    area = rng.integers(500, 4000, n_rows)            # square feet
    bedrooms = rng.integers(1, 6, n_rows)             # 1-5
    bathrooms = np.clip(bedrooms - rng.integers(0, 2, n_rows), 1, None)
    age = rng.integers(0, 40, n_rows)                 # years
    location_score = rng.integers(1, 11, n_rows)      # 1-10
    parking = rng.integers(0, 3, n_rows)              # 0-2 spots

    price = (
        area * 3500
        + bedrooms * 200_000
        + bathrooms * 150_000
        + location_score * 400_000
        + parking * 100_000
        - age * 30_000
        + rng.normal(0, 300_000, n_rows)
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
