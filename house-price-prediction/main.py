"""Run the full pipeline:
SQL database -> clean -> feature engineering comparison -> train -> evaluate -> predict."""

from src import config, database
from src.compare import compare_feature_sets, print_comparison, save_report
from src.data_generator import generate_house_data
from src.evaluate import plot_actual_vs_predicted
from src.feature_engineering import add_features
from src.predict import predict_price
from src.preprocessing import clean, explore, split_data
from src.train import save_model, train_and_select


def main() -> None:
    # 1. Build the SQL database
    print("[1/6] Creating database and inserting data...")
    database.create_table()
    df = generate_house_data()
    n = database.insert_houses(df)
    print(f"      Inserted {n} rows into {config.DB_PATH.name}")

    # 2. Load from SQL
    print("[2/6] Loading data with SQL query...")
    df = database.load_houses()

    # 3. Explore and clean
    print("[3/6] Exploring and cleaning data...")
    explore(df)
    df = clean(df)

    # 4. Feature engineering: baseline vs engineered LinearRegression
    print("[4/6] Feature engineering (LinearRegression: baseline vs engineered)...")
    results = {}
    label = "Project data (non-linear)" if config.NONLINEAR_DATA else "Project data (linear)"
    results[label] = compare_feature_sets(df)
    print_comparison(label, results[label])

    # control experiment: the original purely linear price formula
    control = generate_house_data(nonlinear=False) if config.NONLINEAR_DATA else None
    if control is not None:
        results["Control: original linear data"] = compare_feature_sets(control)
        print_comparison("Control: original linear data", results["Control: original linear data"])
    save_report(results)

    # 5. Train final models
    features = config.ALL_FEATURES if config.USE_ENGINEERED_FEATURES else config.FEATURES
    print(f"\n[5/6] Training final models on {len(features)} features "
          f"({'engineered' if config.USE_ENGINEERED_FEATURES else 'baseline'})...")
    df = add_features(df)
    X_train, X_test, y_train, y_test = split_data(df, features)
    _, best_model = train_and_select(X_train, X_test, y_train, y_test)
    plot_actual_vs_predicted(best_model, X_test, y_test)
    save_model(best_model, features)

    # 6. Predict a new house
    print("[6/6] Predicting a new house...")
    house = {
        "area_sqft": 1800,
        "bedrooms": 3,
        "bathrooms": 2,
        "age_years": 5,
        "location_score": 8,
        "parking": 1,
    }
    print(f"      Input: {house}")
    print(f"      Predicted price: Rs {predict_price(house):,.0f}")


if __name__ == "__main__":
    main()