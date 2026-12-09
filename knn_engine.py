# knn_engine.py

import polars as pl
import math

# Max heap code (taken from homework, per project rules)
# Some updates have been made to accommodate the KNN engine
class MaxHeap:
    def __init__(self, k):
        self.heap_array = []
        self.k = k
        
    def percolate_up(self, node_index):
        while node_index > 0:
            # compute the parent node's index
            parent_index = (node_index - 1) // 2
            
            # check for a violation of the max heap property
            if self.heap_array[node_index] <= self.heap_array[parent_index]:
                # no violation, so percolate up is done.
                return
            else:
                # swap heap_array[node_index] and heap_array[parent_index]
                # print("   percolate_up() swap: %d <-> %d" % (self.heap_array[parent_index], self.heap_array[node_index]))
                temp = self.heap_array[node_index]
                self.heap_array[node_index] = self.heap_array[parent_index]
                self.heap_array[parent_index] = temp
                
                # continue the loop from the parent node
                node_index = parent_index

    def percolate_down(self, node_index):
        child_index = 2 * node_index + 1
        value = self.heap_array[node_index]

        while child_index < len(self.heap_array):
            # Find the max among the node and all the node's children
            max_value = value
            max_index = -1
            i = 0
            while i < 2 and i + child_index < len(self.heap_array):
                if self.heap_array[i + child_index] > max_value:
                    max_value = self.heap_array[i + child_index]
                    max_index = i + child_index
                i = i + 1

            # check for a violation of the max heap property
            if max_value == value:
                return
            else:
                # swap heap_array[node_index] and heap_array[max_index]
                # print("   percolate_down() swap: %d <-> %d" % (self.heap_array[node_index], self.heap_array[max_index]))
                temp = self.heap_array[node_index]
                self.heap_array[node_index] = self.heap_array[max_index]
                self.heap_array[max_index] = temp
                
                # continue loop from the max index node
                node_index = max_index
                child_index = 2 * node_index + 1

    def insert(self, value):
        # add the new value to the end of the array.
        # print("insert(%d):" % value)
        if len(self.heap_array) < self.k:
            self.heap_array.append(value)
            
            # percolate up from the last index to restore heap property.
            self.percolate_up(len(self.heap_array) - 1)
        elif self.heap_array[0] > value:
            self.heap_array[0] = value
            self.percolate_down(0)
        
    def remove(self):
        # save the max value from the root of the heap.
        # print("remove():")
        max_value = self.heap_array[0]
        
        # move the last item in the array into index 0.
        replace_value = self.heap_array.pop()
        if len(self.heap_array) > 0:
            self.heap_array[0] = replace_value
            
            # percolate down to restore max heap property.
            self.percolate_down(0)
                
        # return the max value
        return max_value
    
    def __len__(self):
        return len(self.heap_array)


# This is the bootstrap!
# (Distance, Date, Next Day Growth)

FEATURE_COLS = [
    "scaled_short_momentum",
    "scaled_volatility",
    "scaled_rel_volume",
    "scaled_moving_avg_ratio",
    "scaled_intraday_range",
    "scaled_long_momentum"
]

def fill_knn(full_dataframe, k, curr_date):
    k_heap = MaxHeap(k)
    date_position = curr_date.select(FEATURE_COLS).row(0)
    for day in full_dataframe.iter_rows(named=True):
        # calculate 6D distance
        
        dist_features = [day[col] for col in FEATURE_COLS]
        date_distance = math.dist(date_position, dist_features)
        day_stats = (date_distance, day["Date"], day["next_day_growth"])
        
        k_heap.insert(day_stats)
    return k_heap.heap_array


def softmax(heap_array):
    temperature = 0.015 # handles the fade -- used a fairly aggressive one
    exp_dist = [math.exp(-x[0]/temperature) for x in heap_array]
    denom = 0
    for num in exp_dist: denom += num
    weights = [num / denom for num in exp_dist]
    #for num in exp_dist: num = num/denom
    weighted_growth_return = [heap_array[i][2]*weights[i] for i in range(len(heap_array))]
    num2 = 0
    for j in weighted_growth_return: num2 += j
    num2-=1
    
    return num2*100

