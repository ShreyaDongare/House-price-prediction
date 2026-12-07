"""Central place for all paths and settings used across the project."""

from pathlib import Path

# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
SQL_DIR = BASE_DIR / "sql"

DB_PATH = DATA_DIR / "house_data.db"
MODEL_PATH = MODEL_DIR / "house_price_model.pkl"
SCHEMA_FILE = SQL_DIR / "schema.sql"
SELECT_FILE = SQL_DIR / "select_houses.sql"

# ---------- Data settings ----------
N_ROWS = 1000

# ---------- Model settings ----------
FEATURES = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "age_years",
    "location_score",
    "parking",
]
TARGET = "price"
TEST_SIZE = 0.2
RANDOM_STATE = 42
