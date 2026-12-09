# data_pipeline.py

import polars as pl

# Load raw data into polars dataframe
def load_raw_data(path):
    return pl.read_csv(path)

# Add 6 feature columns plus next day returns to data frame concurrently
def compute_market_features(curr_dataframe):
    return curr_dataframe.with_columns(
        short_momentum = (pl.col("Close") - pl.col("Close").shift(5))/pl.col("Close").shift(5),
        volatility = pl.col("Close").pct_change().rolling_std(window_size=10),
        rel_volume = pl.col("Volume")/pl.col("Volume").rolling_mean(window_size=20),
        moving_avg_ratio = pl.col("Close").rolling_mean(5)/pl.col("Close").rolling_mean(20),
        intraday_range = (pl.col("High") - pl.col("Low"))/pl.col("Low"),
        long_momentum = (pl.col("Close") - pl.col("Close").shift(20))/pl.col("Close").shift(20),
        next_day_growth = pl.col("Close").shift(-1)/pl.col("Close")
    )

"""
Note:
I didn't personally conceptualize these features, although I did personally code and implement them.
Just sort of looked into popular ones in the quant world. The Google Notebook was helpful for this!
"""

# Add 6 scaled feature columns
def normalize_features(curr_dataframe):
    return curr_dataframe.with_columns(
        scaled_short_momentum = (pl.col("short_momentum") - pl.col("short_momentum").min())/(pl.col("short_momentum").max() - pl.col("short_momentum").min()),
        scaled_volatility = (pl.col("volatility") - pl.col("volatility").min())/(pl.col("volatility").max() - pl.col("volatility").min()),
        scaled_rel_volume = (pl.col("rel_volume") - pl.col("rel_volume").min())/(pl.col("rel_volume").max() - pl.col("rel_volume").min()),
        scaled_moving_avg_ratio = (pl.col("moving_avg_ratio") - pl.col("moving_avg_ratio").min())/(pl.col("moving_avg_ratio").max() - pl.col("moving_avg_ratio").min()),
        scaled_intraday_range = (pl.col("intraday_range") - pl.col("intraday_range").min())/(pl.col("intraday_range").max() - pl.col("intraday_range").min()),
        scaled_long_momentum = (pl.col("long_momentum") - pl.col("long_momentum").min())/(pl.col("long_momentum").max() - pl.col("long_momentum").min()),
    )


def grab_query_vector(curr_dataframe):
    # Grab last day for later reference before nulls are dropped
    latest_day = curr_dataframe.tail(1)

    # Drop rows with null data from rolling/shifted operations
    clean_dataframe = curr_dataframe.drop_nulls()

    return (latest_day, clean_dataframe)

# Uncomment below for quick test! run in terminal: python3 data_pipeline.py
"""# Quick Test
print("--- QUICK TEST ---")
print(clean_dataframe.select(["scaled_short_momentum","scaled_volatility","next_day_growth"]).head(10))
"""