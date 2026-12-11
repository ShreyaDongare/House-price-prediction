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

# True  -> sample prices contain realistic non-linear effects
#          (diminishing returns on area, location x area, age x rooms)
# False -> original purely linear price formula (used as a control experiment)
NONLINEAR_DATA = True

# ---------- Model settings ----------
FEATURES = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "age_years",
    "location_score",
    "parking",
]

# Features created in src/feature_engineering.py
ENGINEERED_FEATURES = [
    "log_area",
    "rooms_age",
    "area_x_location",
    "area_per_bedroom",
]
ALL_FEATURES = FEATURES + ENGINEERED_FEATURES

# True  -> final model is trained on FEATURES + ENGINEERED_FEATURES
# False -> final model uses only the original FEATURES (baseline)
USE_ENGINEERED_FEATURES = True

# ---------- Model selection (Ridge / Lasso) ----------
BEST_MODEL_PATH = MODEL_DIR / "best_regularized_model.pkl"
# alpha values tried by GridSearchCV: 0.01 ... 100000 (15 values, log-spaced)
ALPHAS = [round(10 ** x, 4) for x in [-2 + i * 0.5 for i in range(15)]]
CV_FOLDS = 5

TARGET = "price"
TEST_SIZE = 0.2
RANDOM_STATE = 42