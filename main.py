# main.py

from data_pipeline import load_raw_data, compute_market_features, normalize_features, grab_query_vector
from knn_engine import fill_knn, softmax

# loading data
dataframe = load_raw_data("data/spy_us_d.csv")
dataframe = compute_market_features(dataframe)
dataframe = normalize_features(dataframe)
latest_day, clean = grab_query_vector(dataframe)
k = 20

# populating list with k nearest neihbors
knn_list = fill_knn(clean, k, latest_day)

# applies a softmax to weight closer dates more heavily than far ones and then calculates a weighted average on the projected percent growth
percent_growth = softmax(knn_list)

print(f"Projected next day return: {percent_growth:.4}%")