"""All SQL / database work: create the table, insert rows, load data."""

import sqlite3
from pathlib import Path

import pandas as pd

from src import config


def get_connection(db_path: Path = config.DB_PATH) -> sqlite3.Connection:
    """Open a connection to the SQLite database (creates the file if needed)."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(db_path)


def create_table(db_path: Path = config.DB_PATH) -> None:
    """Run sql/schema.sql to (re)create the `houses` table."""
    schema = config.SCHEMA_FILE.read_text()
    with get_connection(db_path) as conn:
        conn.executescript(schema)


def insert_houses(df: pd.DataFrame, db_path: Path = config.DB_PATH) -> int:
    """Insert every row of the DataFrame into the `houses` table."""
    columns = config.FEATURES + [config.TARGET]
    placeholders = ", ".join("?" for _ in columns)
    sql = f"INSERT INTO houses ({', '.join(columns)}) VALUES ({placeholders})"

    rows = df[columns].values.tolist()
    with get_connection(db_path) as conn:
        conn.executemany(sql, rows)
    return len(rows)


def load_houses(db_path: Path = config.DB_PATH) -> pd.DataFrame:
    """Load the training data using sql/select_houses.sql."""
    query = config.SELECT_FILE.read_text()
    conn = get_connection(db_path)
    try:
        return pd.read_sql_query(query, conn)
    finally:
        conn.close()
