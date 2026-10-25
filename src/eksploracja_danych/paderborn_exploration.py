import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import seaborn as sns

from przygotowanie_danych.paderborn_prep import PADERBORN_ROOT, create_full_dataset_for_bearing

df_healthy, _, _ = create_full_dataset_for_bearing(PADERBORN_ROOT, mode='healthy')
df_damaged, _, _ = create_full_dataset_for_bearing(PADERBORN_ROOT, mode='damaged')

df_full = pd.concat([df_healthy, df_damaged], ignore_index=True)

print(df_healthy.columns, "\n", df_damaged.columns)
print(df_healthy.head(15), "\n", df_damaged.head())

# Wykresy pudełkowe i skrzypcowe dla zdrowych i uszkodzonych łożysk

features = [
    ('RMS', 'Wartość RMS'),
    ('Kurtosis', 'Kurtoza'),
    ('Skewness', 'Skośność'),
    ('Crest_Factor', 'Współczynnik grzebienia'),
    ('Shape_Factor', 'Współczynnik kształtu'),
    ('Freq_Centroid', 'Centroid częstotliwości'),
    ('Freq_RMS', 'RMS częstotliwości'),
]

colors = {
    "Healthy": "#1f77b4",
    "Outer_Race": "#d62728",
    "Inner_Race": "#ff7f0e",
    "Combined": "#2ca02c"
}

order = ["Healthy", "Outer_Race", "Inner_Race", "Combined"]

fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(14, 8))

df_specific = df_full[(df_full['Rotation_Speed'] == 'N15')&(df_full['Torque'] == 'M07')&(df_full['Force'] == 'F10')]

# Wykres pudełkowy
for ax, (feature, label) in zip(axes.flatten(), features):
    sns.boxplot(data=df_specific, x='Fault_Type', y=feature,
                ax=ax, order=order, hue='Fault_Type', palette=colors)
    ax.set_title(f"Wykres pudełkowy dla: {label}")
    ax.set_ylabel(label)
    ax.set_xlabel("Stan łożyska")

axes.flatten()[-1].axis('off')
axes.flatten()[-2].axis('off')

plt.suptitle("Porównanie cech dla zdrowych i uszkodzonych łożysk", fontsize=20)
plt.tight_layout()
plt.show()

# Wykres skrzypcowy
fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(14, 8))
for ax, (feature, label) in zip(axes.flatten(), features):
    sns.violinplot(data=df_specific, x='Fault_Type', y=feature, ax=ax, order=order, hue='Fault_Type', palette=colors)
    ax.set_title(f"Wykres skrzypcowy dla: {label}")
    ax.set_ylabel(label)
    ax.set_xlabel("Stan łożyska")

axes.flatten()[-1].axis('off')
axes.flatten()[-2].axis('off')

plt.suptitle("Porównanie cech dla zdrowych i uszkodzonych łożysk", fontsize=20)
plt.tight_layout()
plt.show()