import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from przygotowanie_danych.nasa_bearing_prep import create_full_dataset_for_bearing, PATHDIR_TEST1, PATHDIR_TEST2, PATHDIR_TEST3

column = 'B1_X'

# Wczytanie danych dla testu nr. 1 i lozysko nr. 1:
df_test_1, amps, freqs = create_full_dataset_for_bearing(PATHDIR_TEST1, 1, column)
print(df_test_1.head())
print(df_test_1.columns)

# Spektogram dla wybrnego lozyska i ewentualnie osi:
plt.title(f"Spektogram dla {column}")
plt.figure(figsize=(10, 5), layout='constrained')
plt.plot(freqs, amps, 'b')
plt.show()