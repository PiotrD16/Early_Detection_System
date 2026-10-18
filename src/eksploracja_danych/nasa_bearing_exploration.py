import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from przygotowanie_danych.nasa_bearing_prep import create_full_dataset_for_bearing, PATHDIR_TEST1, PATHDIR_TEST2, PATHDIR_TEST3

bearing = 'B1'
test = 2

df, waterfall_matrix, freqs = create_full_dataset_for_bearing(PATHDIR_TEST2, test, bearing)

# Wykresy kurtozy i RMS dla testu nr. 2 w łożysku nr. 1:

plt.figure(figsize=(16, 8))

plt.subplot(2, 3, 1)
plt.title(f"Wykres RMS dla testu nr. {test} w łożysku {bearing}")
plt.xlabel("Numer pliku")
plt.ylabel("Wartość RMS [g]")
plt.plot(df.index, df[f"{bearing}_RMS"], color='blue')

plt.subplot(2, 3, 2)
plt.title(f"Wykres kurtozy dla testu nr. {test} w łożysku {bearing}")
plt.xlabel("Numer pliku")
plt.ylabel("Wartość kurtozy")
plt.plot(df.index, df[f"{bearing}_Kurtosis"], color='red')

plt.subplot(2, 3, 3)
plt.title(f"Wykres współczynnika szczytu dla testu nr. {test} w łożysku {bearing}")
plt.xlabel("Numer pliku")
plt.ylabel("Wartość współczynnika szczytu")
plt.plot(df.index, df[f"{bearing}_Crest_Factor"], color='green')

plt.subplot(2, 3, 4)
plt.title(f"Wykres współczynnika kształtu dla testu nr. {test} w łożysku {bearing}")
plt.xlabel("Numer pliku")
plt.ylabel("Wartość współczynnika kształtu")
plt.plot(df.index, df[f"{bearing}_Shape_Factor"], color='navy')

plt.subplot(2, 3, 5)
plt.title(f"Wykres współczynnika marginesu dla testu nr. {test} w łożysku {bearing}")
plt.xlabel("Numer pliku")
plt.ylabel("Wartość współczynnika marginesu")
plt.plot(df.index, df[f"{bearing}_Margin_Factor"], color='brown')

plt.tight_layout()
plt.show()