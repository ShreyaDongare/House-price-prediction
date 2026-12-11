"""Model selection pipeline: choose the best regularized regression.

Step 1  Pipeline = StandardScaler + (Ridge or Lasso)
Step 2  GridSearchCV tunes `alpha` for both Ridge and Lasso and picks the winner
Step 3  Report the best model's performance and save it

Run:  python -m src.model_selection
"""

import json
import sys

import joblib
import matplotlib
matplotlib.use("Agg")  # works without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config, database
from src.data_generator import generate_house_data
from src.feature_engineering import add_features
from src.preprocessing import clean, split_data


# ---------------------------------------------------------------
# Step 1: pipeline (scaler + regularized regression)
# ---------------------------------------------------------------
def build_pipeline() -> Pipeline:
    """StandardScaler followed by a regressor (GridSearchCV swaps Ridge / Lasso in)."""
    return Pipeline([("scaler", StandardScaler()), ("model", Ridge())])


# ---------------------------------------------------------------
# Step 2: grid of models and alpha values
# ---------------------------------------------------------------
def build_param_grid(alphas) -> list:
    """Two sub-grids: Ridge with every alpha, and Lasso with every alpha."""
    return [
        {"model": [Ridge()], "model__alpha": list(alphas)},
        {"model": [Lasso(max_iter=100_000)], "model__alpha": list(alphas)},
    ]


def _metrics(model, X, y) -> dict:
    pred = model.predict(X)
    return {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "R2": float(r2_score(y, pred)),
    }


def load_dataset() -> pd.DataFrame:
    """Load houses from the SQL database (created first if it does not exist yet)."""
    if not config.DB_PATH.exists():
        database.create_table()
        database.insert_houses(generate_house_data())
    return add_features(clean(database.load_houses()))


def run_model_selection(df: pd.DataFrame,
                        features=None,
                        alphas=None,
                        cv_folds: int = config.CV_FOLDS,
                        model_path=config.BEST_MODEL_PATH,
                        report_dir=config.REPORT_DIR,
                        verbose: bool = True) -> dict:
    """Tune Ridge and Lasso with GridSearchCV, evaluate the winner, save it."""
    features = features or (
        config.ALL_FEATURES if config.USE_ENGINEERED_FEATURES else config.FEATURES
    )
    alphas = alphas or config.ALPHAS

    # The test set is kept aside: GridSearchCV only ever sees the training rows.
    X_train, X_test, y_train, y_test = split_data(df, features)

    search = GridSearchCV(
        build_pipeline(),
        build_param_grid(alphas),
        cv=KFold(n_splits=cv_folds, shuffle=True, random_state=config.RANDOM_STATE),
        scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"},
        refit="rmse",              # the winner is the lowest cross-validated RMSE
        n_jobs=-1,
    )
    search.fit(X_train, y_train)

    # ---- every candidate tried ----
    cv = pd.DataFrame(search.cv_results_)
    candidates = pd.DataFrame(
        {
            "model": cv["param_model"].map(lambda m: type(m).__name__),
            "alpha": cv["param_model__alpha"].astype(float),
            "cv_rmse": -cv["mean_test_rmse"],
            "cv_r2": cv["mean_test_r2"],
        }
    )
    best_per_model = candidates.loc[candidates.groupby("model")["cv_rmse"].idxmin()]
    best_per_model = best_per_model.sort_values("cv_rmse").reset_index(drop=True)

    # ---- the winner ----
    best = search.best_estimator_
    best_name = type(best.named_steps["model"]).__name__
    best_alpha = float(search.best_params_["model__alpha"])
    coefs = pd.Series(best.named_steps["model"].coef_, index=features)

    result = {
        "best_model": best_name,
        "best_alpha": best_alpha,
        "features_used": list(features),
        "cv_folds": cv_folds,
        "alphas_tried": list(alphas),
        "cv": {
            "RMSE": float(-search.cv_results_["mean_test_rmse"][search.best_index_]),
            "R2": float(search.cv_results_["mean_test_r2"][search.best_index_]),
        },
        "test": _metrics(best, X_test, y_test),
        "best_per_model": best_per_model.round(4).to_dict(orient="records"),
        "coefficients_scaled": coefs.round(0).to_dict(),
        "zeroed_features": [f for f, c in coefs.items() if c == 0],
        "alpha_at_edge_of_grid": best_alpha in (min(alphas), max(alphas)),
    }

    # ---- plain LinearRegression (same scaler, same split) for comparison ----
    plain = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    plain.fit(X_train, y_train)
    result["plain_linear_regression_test"] = _metrics(plain, X_test, y_test)

    # ---- save the model (same bundle format that src/predict.py loads) ----
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": best, "features": list(features), "best_params": {"model": best_name, "alpha": best_alpha}},
        model_path,
    )

    save_outputs(result, candidates, report_dir)
    if verbose:
        print_report(result, model_path)
    return result


# ---------------------------------------------------------------
# Step 3: report
# ---------------------------------------------------------------
def print_report(r: dict, model_path) -> None:
    print("\nBest model per type (lowest cross-validated RMSE):")
    for row in r["best_per_model"]:
        print(f"  {row['model']:<6} alpha={row['alpha']:<10g} CV RMSE={row['cv_rmse']:>10,.0f}   CV R2={row['cv_r2']:.4f}")

    print(f"\nWinner: {r['best_model']} with alpha = {r['best_alpha']:g}")
    print(f"  Cross-validation : RMSE {r['cv']['RMSE']:,.0f}   R2 {r['cv']['R2']:.4f}")
    t, p = r["test"], r["plain_linear_regression_test"]
    print(f"  Test set (unseen): MAE {t['MAE']:,.0f}   RMSE {t['RMSE']:,.0f}   R2 {t['R2']:.4f}")
    print(f"  Plain LinearRegression for comparison: MAE {p['MAE']:,.0f}   RMSE {p['RMSE']:,.0f}   R2 {p['R2']:.4f}")

    print("\nCoefficients (features are standardised, so sizes are comparable):")
    for name, value in sorted(r["coefficients_scaled"].items(), key=lambda kv: -abs(kv[1])):
        note = "   <- removed by Lasso" if name in r["zeroed_features"] else ""
        print(f"  {name:<18}{value:>14,.0f}{note}")

    if r["alpha_at_edge_of_grid"]:
        print("\nWarning: the best alpha is at the edge of the grid - widen ALPHAS in src/config.py.")
    print(f"\nModel saved to {model_path}")


def save_outputs(result: dict, candidates: pd.DataFrame, report_dir) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)

    (report_dir / "model_selection_results.json").write_text(json.dumps(result, indent=2))
    candidates.round(4).to_csv(report_dir / "model_selection_candidates.csv", index=False)

    # plot: cross-validated error against alpha, one line per model
    plt.figure(figsize=(7, 4.5))
    for name, group in candidates.groupby("model"):
        group = group.sort_values("alpha")
        plt.plot(group["alpha"], group["cv_rmse"], marker="o", label=name)
    plt.axvline(result["best_alpha"], color="gray", linestyle="--", label=f"best: {result['best_model']}")
    plt.xscale("log")
    plt.xlabel("alpha (log scale)")
    plt.ylabel("Cross-validated RMSE")
    plt.title("Ridge vs Lasso: tuning alpha with GridSearchCV")
    plt.legend()
    plt.tight_layout()
    plt.savefig(report_dir / "alpha_search.png", dpi=150)
    plt.close()


def main() -> None:
    result = run_model_selection(load_dataset())
    print(f"Plot and reports saved in {config.REPORT_DIR}")
    return result


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as err:
        sys.exit(f"Error: {err}")