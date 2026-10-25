from crc32c import crc32
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
test_ratio = 0.2

def is_id_in_test_set(id : str, test_ratio: float):
    return crc32(np.int32(id)) < test_ratio * 2 ** 32

def split_train_test_by_id(data, test_ratio, column):
    ids = data[column]
    in_test_set = ids.apply(lambda x: is_id_in_test_set(x, test_ratio))
    # return TRAIN, TEST
    return data.loc[~in_test_set], data.loc[in_test_set]