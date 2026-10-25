import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from przygotowanie_danych.mafaulda_prep import create_full_dataset_for_bearing, NORMAL_DIR, IMBALANCE_DIR
import sys
import seaborn as sns

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
target_col = 'Underhang_Axial'

df, waterfall_matrix, freqs = create_full_dataset_for_bearing(NORMAL_DIR, target_col)
df_imbalance, _, _ = create_full_dataset_for_bearing(IMBALANCE_DIR, target_col)
imbalance_Skewness = df_imbalance[f"{target_col}_Skewness"]

# Wykresy: Rotation_Frequency, {target_col}_RMS, {target_col}_Kurtosis, {target_col}_Skewness,
#          {target_col}_Max_Amp, {target_col}_Crest_Factor, {target_col}_Shape_Factor,
#          {target_col}_Freq_Centroid, {target_col}_Freq_RMS

plot_features = ["RMS", "Kurtoza",
                "Max_Amp", "Wsp_Sczytu",
                 "Wsp_Kszałtu", "Freq_Centroid",
                 "Freq_RMS", "Margin_Factor"]

plot_features_df = [f"{target_col}_RMS", f"{target_col}_Kurtosis",
                 f"{target_col}_Max_Amp", f"{target_col}_Crest_Factor", f"{target_col}_Shape_Factor",
                 f"{target_col}_Freq_Centroid", f"{target_col}_Freq_RMS", f"{target_col}_Margin_Factor"]

colors = ['blue', 'red', 'green', 'navy', 'brown', 'purple', 'cyan', 'orange']

fig, axes = plt.subplots(3, 3, figsize=(16,10))

x_values = df["Rotation_Frequency"]

for i, ax in enumerate(axes.flatten()):
    if i >= len(plot_features):
        break
    ax.set_title(f"Wykres {plot_features[i]} dla {target_col}")
    ax.set_xlabel("Częstotliwość obrotów [Hz]")
    ax.set_ylabel(f"Wartość {plot_features[i]}")
    ax.plot(x_values, df[plot_features_df[i]], color=colors[i], marker='o')
    ax.grid(True, linestyle='-', linewidth=0.5)

axes.flatten()[-1].axis('off')

plt.tight_layout()
plt.show()

df_normal = df.sort_values("Rotation_Frequency")
df_imbalance = df_imbalance.sort_values("Rotation_Frequency")

# Porównanie skośności dla zdrowej i uszkodzonej próbki

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].set_title(f"Porównanie skośności w kanale {target_col}")
axes[0].set_xlabel("Częstotliwość obrotów [Hz]")
axes[0].set_ylabel("Wartość skośności")
axes[0].plot(df_normal["Rotation_Frequency"], df_normal[f"{target_col}_Skewness"], color='blue', label='Zdrowa próbka', marker='o')
axes[0].scatter(df_imbalance["Rotation_Frequency"], df_imbalance[f"{target_col}_Skewness"], color='red', label='Uszkodzona próbka', s=20)
axes[0].legend()

axes[1].set_title(f"Porównanie RMS w kanale {target_col}")
axes[1].set_xlabel("Częstotliwość obrotów [Hz]")
axes[1].set_ylabel("Wartość RMS")
axes[1].plot(df_normal["Rotation_Frequency"], df_normal[f"{target_col}_RMS"], color='blue', label='Zdrowa próbka', marker='o')
axes[1].scatter(df_imbalance["Rotation_Frequency"], df_imbalance[f"{target_col}_RMS"], color='red', label='Uszkodzona próbka', s=20)
axes[1].legend()

plt.show()

# Macierz korelacji
df_num_vals, df_num_vals_imbalance = df.select_dtypes(include='number').corr(), df_imbalance.select_dtypes(include='number').corr()

plt.figure(figsize=(16,12))
# sns.heatmap(df_num_vals, annot=True, cmap="coolwarm",
#     fmt=".2f", vmin=-1, vmax=1, linewidths=0.5,)
# plt.title("Zdrowe łożysko")

sns.heatmap(df_num_vals_imbalance, annot=True, cmap="coolwarm",
    fmt=".2f", vmin=-1, vmax=1, linewidths=0.5,)
plt.title("Niewyważone łożysko")

plt.tight_layout()
plt.show()