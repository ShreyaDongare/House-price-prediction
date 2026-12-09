"""Compare a LinearRegression trained on original features (baseline)
against one trained on original + engineered features."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

from src import config
from src.feature_engineering import add_features
from src.preprocessing import split_data


def _score(df: pd.DataFrame, features: list) -> dict:
    """Fit LinearRegression on `features` and return test-set + 5-fold CV metrics."""
    X_train, X_test, y_train, y_test = split_data(df, features)
    model = LinearRegression().fit(X_train, y_train)
    pred = model.predict(X_test)

    cv = cross_val_score(
        LinearRegression(),
        df[features],
        df[config.TARGET],
        cv=KFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE),
        scoring="r2",
    )
    return {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "R2": r2_score(y_test, pred),
        "CV_R2_mean": cv.mean(),
        "CV_R2_std": cv.std(),
    }


def compare_feature_sets(df: pd.DataFrame) -> pd.DataFrame:
    """Return a table with baseline vs engineered metrics and the change."""
    df = add_features(df)
    base = _score(df, config.FEATURES)
    eng = _score(df, config.ALL_FEATURES)

    table = pd.DataFrame({"Baseline": base, "Engineered": eng}).T
    table.loc["Change (%)"] = [
        # error metrics: negative % = improvement; R2 rows: positive % = improvement
        100 * (eng[k] - base[k]) / abs(base[k]) if k != "CV_R2_std" else np.nan
        for k in table.columns
    ]
    return table


def print_comparison(title: str, table: pd.DataFrame) -> None:
    print(f"\n  {title}")
    shown = table.copy()
    shown["MAE"] = shown["MAE"].map("{:,.0f}".format)
    shown["RMSE"] = shown["RMSE"].map("{:,.0f}".format)
    for col in ["R2", "CV_R2_mean", "CV_R2_std"]:
        shown[col] = shown[col].map("{:.4f}".format)
    shown.loc["Change (%)", ["MAE", "RMSE"]] = [
        f"{table.loc['Change (%)', c]:+.2f}%" for c in ["MAE", "RMSE"]
    ]
    shown.loc["Change (%)", ["R2", "CV_R2_mean"]] = [
        f"{table.loc['Change (%)', c]:+.3f}%" for c in ["R2", "CV_R2_mean"]
    ]
    shown.loc["Change (%)", "CV_R2_std"] = ""
    print(shown.to_string())


def save_report(results: dict) -> None:
    """Write reports/feature_engineering_results.csv and a Markdown report."""
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)

    frames = []
    for name, table in results.items():
        t = table.copy()
        t.insert(0, "Dataset", name)
        frames.append(t.reset_index(names="Model"))
    pd.concat(frames).to_csv(config.REPORT_DIR / "feature_engineering_results.csv", index=False)

    lines = [
        "# Feature Engineering Report",
        "",
        "Model: `LinearRegression`. Same train/test split and same 5-fold CV for both rows.",
        "",
        "Engineered features added: " + ", ".join(f"`{f}`" for f in config.ENGINEERED_FEATURES),
        "",
    ]
    for name, t in results.items():
        b, e, c = t.loc["Baseline"], t.loc["Engineered"], t.loc["Change (%)"]
        lines += [
            f"## {name}",
            "",
            "| Model | MAE | RMSE | R² (test) | R² (5-fold CV) |",
            "|---|---|---|---|---|",
            f"| Baseline | {b.MAE:,.0f} | {b.RMSE:,.0f} | {b.R2:.4f} | {b.CV_R2_mean:.4f} ± {b.CV_R2_std:.4f} |",
            f"| Engineered | {e.MAE:,.0f} | {e.RMSE:,.0f} | {e.R2:.4f} | {e.CV_R2_mean:.4f} ± {e.CV_R2_std:.4f} |",
            f"| Change | {c.MAE:+.2f}% | {c.RMSE:+.2f}% | {c.R2:+.3f}% | {c.CV_R2_mean:+.3f}% |",
            "",
        ]
    (config.REPORT_DIR / "feature_engineering_report.md").write_text("\n".join(lines))
    print(f"\n  Saved: reports/feature_engineering_results.csv, reports/feature_engineering_report.md")