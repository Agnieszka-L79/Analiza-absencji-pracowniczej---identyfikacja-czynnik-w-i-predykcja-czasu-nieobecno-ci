import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    DAY_NAMES,
    EDUCATION_NAMES,
    OUTPUT_DIR,
    REASON_NAMES,
    TARGET_COL,
)
from src.data_prep import load_raw_data


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw_data()

    print("=== PODSTAWOWE INFORMACJE ===")
    print(f"Wymiary zbioru: {df.shape}")
    print(f"Liczba unikalnych pracowników (ID): {df['ID'].nunique()}")
    print(f"Braki danych (NaN): {df.isnull().sum().sum()}")
    print(f"Rekordy z Month of absence == 0: {(df['Month of absence'] == 0).sum()}")
    print(f"Rekordy z Disciplinary failure == 1: {(df['Disciplinary failure'] == 1).sum()}")

    # Statystyki opisowe zmiennych numerycznych
    desc = df.describe().T[["count", "mean", "std", "min", "50%", "max"]]
    desc.to_csv(OUTPUT_DIR / "eda_statystyki_opisowe.csv")

    df_valid = df[df["Month of absence"] > 0].copy()
    df_valid["Day_name"] = df_valid["Day of the week"].map(DAY_NAMES)
    df_valid["Reason_name"] = df_valid["Reason for absence"].map(REASON_NAMES)
    df_valid["Education_name"] = df_valid["Education"].map(EDUCATION_NAMES)

    # Weryfikacja mapowania miesięcy na kody Seasons (półkula południowa - Brazylia)
    season_month_ct = pd.crosstab(df_valid["Month of absence"], df_valid["Seasons"])
    season_month_ct.to_csv(OUTPUT_DIR / "eda_miesiace_vs_seasons.csv")

    # Agregacja według przyczyn absencji (ICD + kody pozamedyczne)
    reasons_summary = (
        df_valid.groupby(["Reason for absence", "Reason_name"])[TARGET_COL]
        .agg(liczba_zdarzen="count", srednia_h="mean", mediana_h="median", suma_h="sum")
        .sort_values("suma_h", ascending=False)
    )
    reasons_summary.to_csv(OUTPUT_DIR / "eda_przyczyny_absencji.csv")

    # Analiza sezonowości: miesiąc oraz dzień tygodnia
    monthly = (
        df_valid.groupby("Month of absence")[TARGET_COL]
        .agg(liczba_zdarzen="count", srednia_h="mean", mediana_h="median", suma_h="sum")
    )
    monthly.to_csv(OUTPUT_DIR / "eda_sezonowosc_miesiace.csv")

    daily = (
        df_valid.groupby(["Day of the week", "Day_name"])[TARGET_COL]
        .agg(liczba_zdarzen="count", srednia_h="mean", mediana_h="median", suma_h="sum")
    )
    daily.to_csv(OUTPUT_DIR / "eda_sezonowosc_dni_tygodnia.csv")

    # Wykres 1: Rozkład zmiennej celu
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(df_valid[TARGET_COL], bins=30, color="#2b5c8f", edgecolor="white")
    axes[0].axvline(df_valid[TARGET_COL].mean(), color="crimson", linestyle="--", label=f"Średnia: {df_valid[TARGET_COL].mean():.2f} h")
    axes[0].axvline(df_valid[TARGET_COL].median(), color="darkorange", linestyle="-.", label=f"Mediana: {df_valid[TARGET_COL].median():.1f} h")
    axes[0].set_title("Rozkład czasu absencji (godziny)")
    axes[0].set_xlabel("Czas absencji [h]")
    axes[0].set_ylabel("Liczba zdarzeń")
    axes[0].legend()

    axes[1].boxplot(df_valid[TARGET_COL], vert=False)
    axes[1].set_title("Wykres pudełkowy czasu absencji")
    axes[1].set_xlabel("Czas absencji [h]")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "wykres_01_rozklad_celu.png", dpi=150)
    plt.close()

    # Wykres 2: Sezonowość wg miesiąca i dnia tygodnia
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].bar(monthly.index, monthly["srednia_h"], color="#3b7ea1", label="Średnia [h]")
    axes[0].plot(monthly.index, monthly["mediana_h"], color="crimson", marker="o", label="Mediana [h]")
    axes[0].set_xticks(range(1, 13))
    axes[0].set_title("Absencja według miesiąca")
    axes[0].set_xlabel("Miesiąc")
    axes[0].set_ylabel("Godziny absencji")
    axes[0].legend()

    days_labels = [DAY_NAMES[d] for d in daily.index.get_level_values(0)]
    axes[1].bar(days_labels, daily["srednia_h"], color="#4a9079", label="Średnia [h]")
    axes[1].plot(days_labels, daily["mediana_h"], color="crimson", marker="o", label="Mediana [h]")
    axes[1].set_title("Absencja według dnia tygodnia")
    axes[1].set_xlabel("Dzień tygodnia")
    axes[1].set_ylabel("Godziny absencji")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "wykres_02_sezonowosc.png", dpi=150)
    plt.close()

    # Wykres 3: Top 10 przyczyn absencji według łącznej liczby godzin
    top10_reasons = reasons_summary.head(10).reset_index().iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(top10_reasons["Reason_name"], top10_reasons["suma_h"], color="#2b5c8f")
    ax.set_title("Top 10 przyczyn absencji według łącznego czasu nieobecności")
    ax.set_xlabel("Łączny czas absencji [h]")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "wykres_03_top10_przyczyn.png", dpi=150)
    plt.close()

    print("Zapisano tabele i wykresy EDA w katalogu outputs/.")


if __name__ == "__main__":
    main()