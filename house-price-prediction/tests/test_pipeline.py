"""Basic tests. Run with:  pytest"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, database
from src.data_generator import generate_house_data
from src.preprocessing import clean, split_data


def test_generated_data_shape():
    df = generate_house_data(200)
    assert len(df) == 200
    assert set(config.FEATURES + [config.TARGET]) <= set(df.columns)
    assert (df[config.TARGET] > 0).all()


def test_database_round_trip(tmp_path):
    db_file = tmp_path / "test.db"
    df = generate_house_data(50)
    database.create_table(db_file)
    assert database.insert_houses(df, db_file) == 50
    loaded = database.load_houses(db_file)
    assert len(loaded) == 50


def test_split_sizes():
    df = clean(generate_house_data(100))
    X_train, X_test, y_train, y_test = split_data(df)
    assert len(X_train) == 80 and len(X_test) == 20


def test_engineered_features_added():
    from src.feature_engineering import add_features

    df = add_features(generate_house_data(100))
    for col in config.ENGINEERED_FEATURES:
        assert col in df.columns
    assert df[config.ENGINEERED_FEATURES].notna().all().all()
    # rooms_age must equal (bedrooms + bathrooms) * age
    expected = (df["bedrooms"] + df["bathrooms"]) * df["age_years"]
    assert (df["rooms_age"] == expected).all()


def test_comparison_table_has_both_models():
    from src.compare import compare_feature_sets

    table = compare_feature_sets(generate_house_data(300))
    assert list(table.index) == ["Baseline", "Engineered", "Change (%)"]
    assert {"MAE", "RMSE", "R2", "CV_R2_mean"} <= set(table.columns)
    
def test_model_selection_chooses_ridge_or_lasso_and_saves_model(tmp_path):
    import joblib
    from src.feature_engineering import add_features
    from src.model_selection import run_model_selection
    from src.predict import predict_price

    df = add_features(generate_house_data(300))
    model_file = tmp_path / "best.pkl"
    alphas = [0.1, 1, 10]

    result = run_model_selection(
        df, alphas=alphas, cv_folds=3, model_path=model_file,
        report_dir=tmp_path, verbose=False,
    )

    assert result["best_model"] in {"Ridge", "Lasso"}
    assert result["best_alpha"] in alphas
    assert result["test"]["R2"] > 0.5
    assert (tmp_path / "alpha_search.png").exists()

    bundle = joblib.load(model_file)                 # saved model loads...
    house = {"area_sqft": 1800, "bedrooms": 3, "bathrooms": 2,
             "age_years": 5, "location_score": 8, "parking": 1}
    assert predict_price(house, model_file) > 0      # ...and predicts raw house inputs
    assert bundle["features"] == result["features_used"]