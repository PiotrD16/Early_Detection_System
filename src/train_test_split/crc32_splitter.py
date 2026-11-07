from crc32c import crc32
import pandas as pd

def is_id_in_test_set(idx : str, test_ratio: float):
    return (crc32(str(idx).encode('utf-8')) & 0xffffffff) < test_ratio * 2**32

def split_train_test_by_id(data, test_ratio, column) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = data[column]
    in_test_set = ids.apply(lambda x: is_id_in_test_set(x, test_ratio))
    # return TRAIN, TEST
    return data.loc[~in_test_set], data.loc[in_test_set]