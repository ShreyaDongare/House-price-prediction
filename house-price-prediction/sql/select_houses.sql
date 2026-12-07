-- Query used to load the training data from the database
SELECT area_sqft,
       bedrooms,
       bathrooms,
       age_years,
       location_score,
       parking,
       price
FROM houses
WHERE price > 0;
