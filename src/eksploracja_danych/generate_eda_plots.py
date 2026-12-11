from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from przygotowanie_danych.mafaulda_prep import (
    IMBALANCE_DIR,
    NORMAL_DIR,
    create_full_dataset_for_bearing as load_mafaulda,
)
from przygotowanie_danych.nasa_bearing_prep import (
    PATHDIR_TEST2,
    create_full_dataset_for_bearing as load_nasa,
)
from przygotowanie_danych.paderborn_prep import (
    PADERBORN_ROOT,
    create_full_dataset_for_bearing as load_paderborn,
)

OUTPUT_DIR = SRC_DIR.parent / "wykresy"
OUTPUT_DIR.mkdir(exist_ok=True)


def generate_nasa_plots():
    print("1/3 Generowanie wykresów dla NASA Bearing...")
    bearing, test = "B1", 2
    df, waterfall_matrix, freqs = load_nasa(PATHDIR_TEST2, test, bearing)
    df = df.sort_values("Timestamp").reset_index(drop=True)

    # --- WYKRES 1: Waterfall ---
    matrix_db = 20 * np.log10(waterfall_matrix + 1e-6)
    extent = [0, waterfall_matrix.shape[1], freqs[0], freqs[-1]]

    plt.figure(figsize=(10, 6), dpi=300)
    plt.imshow(
        matrix_db, cmap="inferno", aspect="auto", origin="lower", extent=extent
    )
    plt.title(f"Mapa widmowa degradacji — NASA Test {test} ({bearing})")
    plt.xlabel("Numer pliku pomiarowego")
    plt.ylabel("Częstotliwość [Hz]")
    plt.colorbar(label="Amplituda [dB]")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_nasa_waterfall.png", dpi=300, bbox_inches="tight")
    plt.close()

    nasa_features = [
        (f"{bearing}_RMS", "Wartość skuteczna RMS [g]", "royalblue"),
        (f"{bearing}_Kurtosis", "Kurtoza nadmiarowa", "crimson"),
        (f"{bearing}_Crest_Factor", "Współczynnik szczytu", "forestgreen"),
        (f"{bearing}_Shape_Factor", "Współczynnik kształtu", "navy"),
        (f"{bearing}_Margin_Factor", "Współczynnik marginesu", "brown"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=300, sharex=True)
    for ax, (col, label, color) in zip(axes.flatten(), nasa_features):
        ax.plot(df.index, df[col], color=color, lw=1.2)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylabel("Wartość")
        ax.grid(True, linestyle="--", alpha=0.5)

    axes.flatten()[-1].axis("off")
    for ax in axes[1, :2]:
        ax.set_xlabel("Numer pliku pomiarowego")
    axes[0, 2].set_xlabel("Numer pliku pomiarowego")

    plt.suptitle(
        f"Trendy wskaźników czasowych — NASA Test {test} ({bearing})",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_nasa_trendy.png", dpi=300, bbox_inches="tight")
    plt.close()

    stages = [
        ("Początek (0–550)", df[f"{bearing}_Skewness"].iloc[0:550], "royalblue"),
        ("Środek (551–650)", df[f"{bearing}_Skewness"].iloc[551:650], "forestgreen"),
        ("Koniec (651+)", df[f"{bearing}_Skewness"].iloc[651:], "crimson"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=300, sharex=True)
    for ax, (title, series, color) in zip(axes, stages):
        ax.hist(series, bins=30, color=color, alpha=0.6, density=True, edgecolor="black", lw=0.4)
        ax.set_title(f"Skośność — {title}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Wartość współczynnika skośności")
        ax.set_ylabel("Gęstość prawdopodobieństwa")
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle(
        f"Ewolucja rozkładu skośności w czasie — NASA Test {test} ({bearing})",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_nasa_skosnosc.png", dpi=300, bbox_inches="tight")
    plt.close()


def generate_mafaulda_plots():
    print("2/3 Generowanie wykresów dla MAFAULDA...")
    target_col = "Underhang_Axial"
    df_norm, _, _ = load_mafaulda(NORMAL_DIR, target_col)
    df_imb, _, _ = load_mafaulda(IMBALANCE_DIR, target_col)

    df_norm = df_norm.sort_values("Rotation_Frequency").reset_index(drop=True)
    df_imb = df_imb.sort_values("Rotation_Frequency").reset_index(drop=True)

    mafaulda_feats = [
        (f"{target_col}_RMS", "RMS [g]", "royalblue"),
        (f"{target_col}_Kurtosis", "Kurtoza", "crimson"),
        (f"{target_col}_Skewness", "Skośność", "darkorange"),
        (f"{target_col}_Max_Amp", "Max_Amp [g]", "forestgreen"),
        (f"{target_col}_Crest_Factor", "Wsp. szczytu", "navy"),
        (f"{target_col}_Shape_Factor", "Wsp. kształtu", "brown"),
        (f"{target_col}_Margin_Factor", "Wsp. marginesu", "teal"),
        (f"{target_col}_Freq_Centroid", "Środek ciężkości widma [Hz]", "purple"),
        (f"{target_col}_Freq_RMS", "Widmowe RMS [Hz]", "darkcyan"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(16, 10), dpi=300)
    x_rot = df_norm["Rotation_Frequency"]

    for ax, (col, label, color) in zip(axes.flatten(), mafaulda_feats):
        ax.plot(x_rot, df_norm[col], color=color, marker="o", markersize=3.5, lw=1.2)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xlabel("Częstotliwość obrotów [Hz]")
        ax.set_ylabel("Wartość")
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle(
        f"Zależność cech stanu zdrowego od prędkości obrotowej — MAFAULDA ({target_col})",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_mafaulda_zdrowe_obroty.png", dpi=300, bbox_inches="tight")
    plt.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    # Skośność
    ax1.plot(
        df_norm["Rotation_Frequency"],
        df_norm[f"{target_col}_Skewness"],
        color="royalblue",
        marker="o",
        markersize=4,
        label="Stan zdrowy (Normal)",
    )
    ax1.scatter(
        df_imb["Rotation_Frequency"],
        df_imb[f"{target_col}_Skewness"],
        color="crimson",
        s=25,
        alpha=0.65,
        label="Niewyważenie (Imbalance)",
    )
    ax1.set_title(f"Porównanie skośności ({target_col})", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Częstotliwość obrotów [Hz]")
    ax1.set_ylabel("Wartość skośności")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    # RMS
    ax2.plot(
        df_norm["Rotation_Frequency"],
        df_norm[f"{target_col}_RMS"],
        color="royalblue",
        marker="o",
        markersize=4,
        label="Stan zdrowy (Normal)",
    )
    ax2.scatter(
        df_imb["Rotation_Frequency"],
        df_imb[f"{target_col}_RMS"],
        color="crimson",
        s=25,
        alpha=0.65,
        label="Niewyważenie (Imbalance)",
    )
    ax2.set_title(f"Porównanie RMS ({target_col})", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Częstotliwość obrotów [Hz]")
    ax2.set_ylabel("Wartość RMS [g]")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle(
        "Porównanie stanu zdrowego i niewyważenia w funkcji prędkości obrotowej — MAFAULDA",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_mafaulda_normal_vs_imbalance.png", dpi=300, bbox_inches="tight")
    plt.close()


def generate_paderborn_plots():
    print("3/3 Generowanie wykresów dla Paderborn...")
    df_pb, _, _ = load_paderborn(PADERBORN_ROOT, mode="all")

    df_cond = df_pb[
        (df_pb["Rotation_Speed"] == "N15")
        & (df_pb["Torque"] == "M07")
        & (df_pb["Force"] == "F10")
    ].copy()

    colors = {
        "Healthy": "#1f77b4",
        "Outer_Race": "#d62728",
        "Inner_Race": "#ff7f0e",
        "Combined": "#2ca02c",
    }
    order = ["Healthy", "Outer_Race", "Inner_Race", "Combined"]
    df_cond = df_cond[df_cond["Fault_Type"].isin(order)]

    pb_features = [
        ("RMS", "Wartość skuteczna RMS [g]"),
        ("Kurtosis", "Kurtoza nadmiarowa"),
        ("Skewness", "Skośność"),
        ("Freq_Centroid", "Środek ciężkości widma [Hz]"),
        ("HF_Energy", "Udział energii wysokich częstotliwości"),
        ("Hilbert_Kurtosis", "Kurtoza z obwiedni Hilberta"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=300)
    for ax, (col, label) in zip(axes.flatten(), pb_features):
        sns.boxplot(
            data=df_cond,
            x="Fault_Type",
            y=col,
            hue="Fault_Type",
            order=order,
            palette=colors,
            legend=False,
            width=0.5,
            fliersize=2.5,
            ax=ax,
        )
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xlabel("Stan łożyska")
        ax.set_ylabel("Wartość")
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle(
        "Rozkłady wybranych cech dla różnych stanów łożysk — Paderborn (N15_M07_F10)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_paderborn_boxplots.png", dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    generate_nasa_plots()
    generate_mafaulda_plots()
    generate_paderborn_plots()
    print(f"\nGotowe! Wszystkie 6 wykresów zapisano w folderze: {OUTPUT_DIR}")