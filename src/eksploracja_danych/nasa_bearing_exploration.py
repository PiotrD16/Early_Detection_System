import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from przygotowanie_danych.nasa_bearing_prep import create_full_dataframe, Fs, PATHDIR_TEST1, PATHDIR_TEST2, PATHDIR_TEST3

# Wczytanie danych dla testu nr. 1:
df_test_1 = create_full_dataframe(PATHDIR_TEST1, no_test=1)
print(df_test_1.head())
print(df_test_1.columns)

plt.title("Spektogram dla Testu nr. 1")
df_test_1.plot(['B1_X_FFT_Band_Low', 'B1_X_FFT_Band_Mid', 'B1_X_FFT_Band_High'],)
plt.show()