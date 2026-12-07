-- Table that stores all house records
DROP TABLE IF EXISTS houses;

CREATE TABLE houses (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    area_sqft      INTEGER NOT NULL,
    bedrooms       INTEGER NOT NULL,
    bathrooms      INTEGER NOT NULL,
    age_years      INTEGER NOT NULL,
    location_score INTEGER NOT NULL,   -- 1 (poor) to 10 (prime)
    parking        INTEGER NOT NULL,   -- number of parking spots
    price          REAL    NOT NULL    -- price in rupees
);
