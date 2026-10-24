import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys

from przygotowanie_danych.paderborn_prep import PADERBORN_ROOT, create_full_dataset_for_bearing

df, fft_matrix, freqs = create_full_dataset_for_bearing(PADERBORN_ROOT)

print(df.head(), "\n", df.shape, "\n", df.info())