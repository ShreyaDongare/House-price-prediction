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
