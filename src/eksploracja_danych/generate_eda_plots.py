from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LogNorm

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from przygotowanie_danych.mafaulda_prep import (
    IMBALANCE_DIR,
    MAFAULDA_ROOT,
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
    extent = [0, waterfall_matrix.shape[1], freqs[0], freqs[-1]]
    positive = waterfall_matrix[waterfall_matrix > 0]

    plt.figure(figsize=(10, 6), dpi=300)
    plt.imshow(
        waterfall_matrix,
        cmap="inferno",
        aspect="auto",
        origin="lower",
        extent=extent,
        norm=LogNorm(vmin=max(float(np.min(positive)), 1e-12), vmax=float(np.max(positive))),
    )
    plt.title(f"Mapa widmowa degradacji — NASA Test {test} ({bearing})")
    plt.xlabel("Numer pliku pomiarowego")
    plt.ylabel("Częstotliwość [Hz]")
    plt.colorbar(label="Amplituda [g]")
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


def _plot_all_features(frame: pd.DataFrame, class_column: str, dataset: str):
    """Plot every computed numeric feature before model feature selection."""
    excluded = {
        class_column,
        "Is_Normal",
        "Path_ID",
        "Filename",
        "Timestamp",
    }
    feature_columns = [
        column
        for column in frame.select_dtypes(include="number").columns
        if column not in excluded
    ]
    classes = [value for value in frame[class_column].dropna().unique()]
    classes = sorted(classes, key=str)
    if not feature_columns or len(classes) < 2:
        raise ValueError(f"Brak cech lub klas do EDA dla {dataset}.")

    ncols = 3
    nrows = int(np.ceil(len(feature_columns) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(16, max(4, nrows * 3.2)),
        squeeze=False,
        dpi=300,
    )
    for ax, feature in zip(axes.flat, feature_columns):
        groups = []
        labels = []
        for class_value in classes:
            values = frame.loc[frame[class_column] == class_value, feature]
            values = values[np.isfinite(values)]
            if len(values):
                groups.append(values.to_numpy())
                labels.append(str(class_value))
        ax.boxplot(groups, tick_labels=labels, showfliers=False)
        ax.set_title(feature.replace("_", " "), fontsize=9)
        ax.set_xlabel(class_column.replace("_", " "))
        if feature.endswith(("_RMS", "_Max_Amp")) or feature == "Hilbert_RMS":
            unit = "Wartość [g]"
        elif feature.endswith(("Freq_Centroid", "Freq_RMS")) or feature == "Rotation_Frequency":
            unit = "Częstotliwość [Hz]"
        else:
            unit = "Wartość [1]"
        ax.set_ylabel(unit)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.tick_params(axis="x", labelrotation=25)
    for ax in axes.flat[len(feature_columns) :]:
        ax.axis("off")

    fig.suptitle(
        f"Wszystkie wyliczone cechy przed selekcją — {dataset}",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path = OUTPUT_DIR / f"eda_{dataset.lower()}_all_features.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Zapisano pełny wykres cech: {output_path}")


def generate_all_feature_plots():
    print("Generowanie jednolitych wykresów wszystkich cech...")

    nasa, _, _ = load_nasa(PATHDIR_TEST2, 2, "B1")
    nasa = nasa.sort_values("Timestamp").reset_index(drop=True)
    nasa["Class"] = np.where(np.arange(len(nasa)) < 530, "Healthy", "Anomaly")
    _plot_all_features(nasa, "Class", "NASA")

    mafa_frames = []
    for axis in (
        "Underhang_Axial",
        "Underhang_Radial",
        "Underhang_Tangential",
    ):
        axis_frame, _, _ = load_mafaulda(MAFAULDA_ROOT, axis)
        mafa_frames.append(axis_frame)
    mafa = mafa_frames[0]
    for axis_frame in mafa_frames[1:]:
        axis_features = axis_frame.drop(
            columns=["Rotation_Frequency", "Is_Normal"], errors="ignore"
        )
        mafa = mafa.merge(axis_features, on="Path_ID", validate="one_to_one")
    mafa["Class"] = np.where(mafa["Is_Normal"] == 1, "Healthy", "Fault")
    _plot_all_features(mafa, "Class", "MAFAULDA")

    paderborn, _, _ = load_paderborn(PADERBORN_ROOT, mode="all")
    _plot_all_features(paderborn, "Fault_Type", "Paderborn")


if __name__ == "__main__":
    generate_nasa_plots()
    generate_mafaulda_plots()
    generate_paderborn_plots()
    generate_all_feature_plots()
    print(f"\nGotowe! Wykresy zapisano w folderze: {OUTPUT_DIR}")