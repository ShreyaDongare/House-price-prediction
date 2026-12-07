"""Run the full pipeline: SQL database -> clean -> train -> evaluate -> predict."""

from src import config, database
from src.data_generator import generate_house_data
from src.evaluate import plot_actual_vs_predicted
from src.predict import predict_price
from src.preprocessing import clean, explore, split_data
from src.train import save_model, train_and_select


def main() -> None:
    # 1. Build the SQL database
    print("[1/5] Creating database and inserting data...")
    database.create_table()
    df = generate_house_data()
    n = database.insert_houses(df)
    print(f"      Inserted {n} rows into {config.DB_PATH.name}")

    # 2. Load from SQL
    print("[2/5] Loading data with SQL query...")
    df = database.load_houses()

    # 3. Explore and clean
    print("[3/5] Exploring and cleaning data...")
    explore(df)
    df = clean(df)

    # 4. Train and evaluate
    print("[4/5] Training models...")
    X_train, X_test, y_train, y_test = split_data(df)
    _, best_model = train_and_select(X_train, X_test, y_train, y_test)
    plot_actual_vs_predicted(best_model, X_test, y_test)
    save_model(best_model)

    # 5. Predict a new house
    print("[5/5] Predicting a new house...")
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
