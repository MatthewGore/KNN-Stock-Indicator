import unittest
import polars as pl
from knn_engine import MaxHeap, softmax
from data_pipeline import compute_market_features

# test_knn.py

class TestKNNProject(unittest.TestCase):
    def test_heap_capacity(self):
        
        # creating heap with max capacity k = 3
        test_heap = MaxHeap(3)

        # pushing dates into heap one by one for test
        test_heap.insert((0.25, "2021-01-01", 1.01))
        test_heap.insert((0.15, "2021-01-02", 0.99))
        test_heap.insert((0.10, "2021-01-03", 1.02))
        test_heap.insert((0.08, "2021-01-04", 1.005))
        test_heap.insert((0.05, "2021-01-05", 1.03))

        self.assertEqual(len(test_heap.heap_array), 3)

        
    def test_market_features_calculation(self):
        # create mock dataframe with manually instantiaed values for easy check
        mock_dataframe = pl.DataFrame({
            "Close": [100.0, 102.0, 104.0, 103.0, 105.0],
            "Volume": [1000, 1100, 1200, 1150, 1300],
            "High": [101.0, 103.0, 105.0, 104.0, 106.0],
            "Low": [99.0, 101.0, 103.0, 102.0, 104.0]
        })

        result_dataframe = compute_market_features(mock_dataframe)

        # growth of first day into next, tested later
        initial_growth = result_dataframe["next_day_growth"][0]

        # check whether expected growth is calculated
        self.assertAlmostEqual(initial_growth, 1.02, places=4)

    def test_softmax(self):
        # AI told me I can test whether results by testing whether two equal distances average to 2%
        dummy_heap = [
            (0.08, "2021-01-01", 1.02),
            (0.08, "2021-01-01", 1.02)
        ]
        
        checker = softmax(dummy_heap)
        self.assertAlmostEqual(checker, 2.0, places=4)
        

    def test_eviction_logic(self):
        test_heap = MaxHeap(2)
        test_heap.insert((0.20, "2021-01-01", 1.01))
        test_heap.insert((0.15, "2021-01-02", 0.99))

        # inserting this should push out the larger 0.20
        test_heap.insert((0.05, "2021-01-03", 1.03))

        distances = [x[0] for x in test_heap.heap_array]
        self.assertNotIn(0.20, distances)
        self.assertIn(0.05, distances)