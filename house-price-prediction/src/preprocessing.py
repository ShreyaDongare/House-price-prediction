"""Explore, clean and split the data."""

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def explore(df: pd.DataFrame) -> None:
    """Print a quick summary of the dataset."""
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))

    print("\nSummary statistics:")
    print(df.describe().round(1).to_string())

    print("\nMissing values per column:")
    print(df.isnull().sum().to_string())

    print("\nCorrelation of each feature with price:")
    print(df.corr()[config.TARGET].sort_values(ascending=False).round(3).to_string())


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates and rows with missing values."""
    before = len(df)
    df = df.drop_duplicates().dropna().reset_index(drop=True)
    print(f"\nCleaning: {before} rows -> {len(df)} rows")
    return df


def split_data(df: pd.DataFrame):
    """Split into train and test sets (features X, target y)."""
    X = df[config.FEATURES]
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
