# benchmark.py

import math, time
from data_pipeline import load_raw_data, compute_market_features, normalize_features, grab_query_vector
from knn_engine import MaxHeap, FEATURE_COLS

K = 20

def get_candidates():
    # loading data
    dataframe = load_raw_data("data/spy_us_d.csv")
    dataframe = compute_market_features(dataframe)
    dataframe = normalize_features(dataframe)
    latest_day, clean = grab_query_vector(dataframe)

    # select only pertinent columns
    today = latest_day.select(FEATURE_COLS).row(0)

    # get candidate days
    candidates = []
    for day in clean.iter_rows(named=True):
        features = [day[col] for col in FEATURE_COLS]
        distance = math.dist(today, features)
        candidates.append((distance, day["Date"], day["next_day_growth"]))
    return candidates

# Moving onto timing
def time_heap(candidates):
    start = time.perf_counter()
    test_heap = MaxHeap(K)
    for item in candidates:
        test_heap.insert(item)
    return time.perf_counter() - start

def time_sort(candidates):
    start = time.perf_counter()
    sorted(candidates)[:K] # slice
    return time.perf_counter() - start

# Run tests at varying sizes
if __name__ == "__main__":
    real_data = get_candidates()
    print(f"{'N':>9} {'heap':>9} {'sort':>9}")
    for multiplier in [1, 10, 100]:
        data = real_data * multiplier
        print(f"{len(data):>9} {time_heap(data):>9.4f} {time_sort(data):>9.4f}")