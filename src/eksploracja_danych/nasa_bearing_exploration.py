import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import seaborn as sns

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from przygotowanie_danych.nasa_bearing_prep import create_full_dataset_for_bearing, PATHDIR_TEST1, PATHDIR_TEST2, PATHDIR_TEST3

bearing = 'B1'
test = 2

df, waterfall_matrix, freqs = create_full_dataset_for_bearing(PATHDIR_TEST2, test, bearing)

# Wykresy dla testu nr. 2 w łożysku nr. 1:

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

# DO ZMIANY: Zrobić 3 różne histogramy dla każdego etapu degradacji: początek, środek i kompletne zniszczenie czyli iles tam ostatnich plików

skewness_beginning = df[f"{bearing}_Skewness"].iloc[0:550]
skewness_middle = df[f"{bearing}_Skewness"].iloc[551:650]
skewness_end = df[f"{bearing}_Skewness"].iloc[651:]

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, sharex=True, figsize=(10,6))

ax1.hist(skewness_beginning, bins=50, color='blue', alpha=0.5)
ax1.set_title(f"Skośność - początek")
ax1.set_xlabel("Wartość współczynnika skośności")
ax1.set_ylabel("Liczba próbek")

ax2.hist(skewness_middle, bins=50, color='green', alpha=0.5)
ax2.set_title(f"Skośność - środek")

ax2.set_xlabel("Wartość współczynnika skośności")
ax2.set_ylabel("Liczba próbek")

ax3.hist(skewness_end, bins=40, color='red', alpha=0.5)
ax3.set_title(f"Skośność - koniec")
ax3.set_xlabel("Wartość współczynnika skośności")
ax3.set_ylabel("Liczba próbek")

plt.tight_layout()
plt.show()

# Macierz korelacji dla NASA Bearing Dataset:
df_num_values = df.select_dtypes(include='number').corr()
plt.figure(figsize=(10,6))
sns.heatmap(df_num_values, annot=True, vmin=-1, vmax=1, cmap='Blues')
plt.tight_layout()
plt.show()