"""Load the saved model and predict the price of a house.

Example:
    python -m src.predict --area 1800 --bedrooms 3 --bathrooms 2 \
        --age 5 --location 8 --parking 1
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src import config
from src.feature_engineering import add_features


def load_model(path=config.MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model found at {path}. Run `python main.py` first."
        )
    bundle = joblib.load(path)
    return bundle["model"], bundle["features"]


def predict_price(house: dict, model_path=config.MODEL_PATH) -> float:
    """Predict the price for one house given as a dictionary."""
    model, features = load_model(model_path)
    # engineered features are rebuilt from the raw inputs, then the model's columns are picked
    row = add_features(pd.DataFrame([house]))[features]
    return float(model.predict(row)[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a house price")
    parser.add_argument("--area", type=int, required=True, help="Area in sq ft")
    parser.add_argument("--bedrooms", type=int, required=True)
    parser.add_argument("--bathrooms", type=int, required=True)
    parser.add_argument("--age", type=int, required=True, help="Age in years")
    parser.add_argument("--location", type=int, required=True, help="Score 1-10")
    parser.add_argument("--parking", type=int, required=True, help="Parking spots")
    parser.add_argument("--model", default=str(config.MODEL_PATH),
                        help="saved model to use (e.g. models/best_regularized_model.pkl)")
    args = parser.parse_args()

    house = {
        "area_sqft": args.area,
        "bedrooms": args.bedrooms,
        "bathrooms": args.bathrooms,
        "age_years": args.age,
        "location_score": args.location,
        "parking": args.parking,
    }
    price = predict_price(house, Path(args.model))
    print(f"Predicted price: Rs {price:,.0f}")


if __name__ == "__main__":
    main()