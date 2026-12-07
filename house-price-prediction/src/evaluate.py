"""Evaluate models and create plots."""

import matplotlib
matplotlib.use("Agg")  # works without a display
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config


def evaluate_model(name, model, X_test, y_test) -> dict:
    """Print and return MAE, RMSE and R2 for a fitted model."""
    pred = model.predict(X_test)
    metrics = {
        "mae": mean_absolute_error(y_test, pred),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "r2": r2_score(y_test, pred),
    }
    print(
        f"  {name:<18} MAE: {metrics['mae']:>11,.0f}   "
        f"RMSE: {metrics['rmse']:>11,.0f}   R2: {metrics['r2']:.3f}"
    )
    return metrics


def plot_actual_vs_predicted(model, X_test, y_test) -> None:
    """Save a scatter plot of actual vs predicted prices."""
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pred = model.predict(X_test)

    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, pred, alpha=0.5)
    low, high = min(y_test.min(), pred.min()), max(y_test.max(), pred.max())
    plt.plot([low, high], [low, high], "r--", label="Perfect prediction")
    plt.xlabel("Actual price")
    plt.ylabel("Predicted price")
    plt.title("Actual vs Predicted House Prices")
    plt.legend()
    plt.tight_layout()

    out = config.REPORT_DIR / "actual_vs_predicted.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Plot saved to {out}")
