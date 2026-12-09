"""Train the models and save the best one."""

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src import config
from src.evaluate import evaluate_model


def get_models() -> dict:
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, random_state=config.RANDOM_STATE, n_jobs=-1
        ),
    }


def train_and_select(X_train, X_test, y_train, y_test):
    """Train every model, compare on the test set, return the best one."""
    best_name, best_model, best_r2 = None, None, -np.inf

    print("\nModel performance on the test set:")
    for name, model in get_models().items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(name, model, X_test, y_test)
        if metrics["r2"] > best_r2:
            best_name, best_model, best_r2 = name, model, metrics["r2"]

    print(f"\nBest model: {best_name} (R2 = {best_r2:.3f})")
    return best_name, best_model


def save_model(model, features, path=config.MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": list(features)}, path)
    print(f"Model saved to {path}")