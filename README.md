Key Points
 - I made a custom implementation of a K nearest neighbor stock indicator, which is a supervised machine learning algorithm that is used to make stock predictions
 - Bootstrap project was the heap that powers the KNN engine, which I modified to theoretically increase statistical accuracy of the findings
    - Calculated 6 features to measure each day of a stock's history using Polars
    - Normalized features and applied a softmax to the distances
        - This allowed me to use a weighted average (with custom temperature) on the predicted next day growth to weight closer days' predictions more strongly
    - Represented each day in 6 dimensional space using these features, which then allows you to calculate Euclidean distance between each day and the target
    - Used a modified version of our homework's MaxHeap class to keep track of the K nearest days
    - Apply weighted average, rather than voting, for a consistent prediction of not just whether a stock will go up or down, but by how much
 - Features calculated:
    -  Momentum
        - Measures percentage return of closing price over last 5 trading days
    - 10-Day Rolling Volatility
        - Measures standard deviation of prices over rolling 10-day window
    - 20-Day Relative Volume
        - Measures whether today's trading volume is high or low compared to recent 20-day average
    - Moving Average Trend Ratio
        - Measures whether short-term momentum is above or below the longer-term trends
    - Intraday Range
        - Measures how far an asset's price moves between its highest and lowest points in a single day, normalized by the low price of the day
    - Longer-Term Price Momentum
        - Gives a wider frame of reference compared to the 5 day relative momentum

Lessons Learned
 - I think I've learned a lot about writing concise code and commenting in doing this assignment
    - Things got complicated and writing clear, commented code greatly reduced mental load at times

Use of AI
 - Made use of the provided Google Notebook for project primarily structure guidance and debugging assistance
    - Helped with formatting some print statements, too
 - Relied on AI for learning polars and some feature calculation research
    - Heavily influenced which features I decided to calculate and the ways I went about calculated them, since there's a lot of different accepted formulas for the same types of features
        - Ultimately relied primarily on my own discretion, using Google Notebook to elucidate the pros and cons of different algorithms

Other notes:
 - My python heap was actually faster than the sorted algorithm, which is very unexpected, since sorted is written with an extremely efficient algorithm and is in C, compared to the heap's pure Python
    - I think I can account for this because the heap only makes comparisons against the largest item to see whether it deserves a spot in the heap
    - This is far less than all of the comparisons and math one by the sorted algorithm, and that's why I think the heap is faster
    - The heap's time grew roughly in proportion to N, as the number of items grew
    - Worst case for heap is O(NlogK), but this isn't usually triggered, because only the one previously mentioned comparison needs to be made a lot of the time
 - Sourced my stock market data from Stooq

Testing
 - test_knn.py provides the prevalent unittests for this assignment, checking the correctness of
    - heap capacity
    - market features calculation
    - softmax
    - eviction logic
 - All tests passed
 - MaxHeap was benchmarked against in benchmark.py against sorted
    - As previously mentioned, the heap outperformed sorted in terms of speed