import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    CLASSIFICATION_THRESHOLD_HOURS,
    DAY_NAMES,
    EDUCATION_NAMES,
    EMPLOYEE_STATIC_COLS,
    NUMERIC_COLS,
    OUTPUT_DIR,
    REASON_NAMES,
    SEASON_NAMES,
    TARGET_COL,
)
from src.data_prep import clean_data, filter_absence_records, load_raw_data


LABEL_MAPS = {
    "Reason for absence": REASON_NAMES,
    "Day of the week": DAY_NAMES,
    "Seasons": SEASON_NAMES,
    "Education": EDUCATION_NAMES,
    "Disciplinary failure": {0: "Nie (0)", 1: "Tak (1)"},
    "Social drinker": {0: "Nie (0)", 1: "Tak (1)"},
    "Social smoker": {0: "Nie (0)", 1: "Tak (1)"},
}


def analyze_zero_hour_records(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Klasyfikuje wszystkie rekordy z zerowym czasem nieobecności w surowym zbiorze."""
    zero_df = raw_df[raw_df[TARGET_COL] == 0].copy()

    def classify_zero(row):
        if row["Month of absence"] == 0:
            return "Niekompletny rekord końcowy (Month == 0)"
        if row["Disciplinary failure"] == 1:
            return "Zdarzenie dyscyplinarne (DF == 1, Reason == 0)"
        return "Inny rekord z czasem 0 h (DF == 0)"

    zero_df["Kategoria_zera"] = zero_df.apply(classify_zero, axis=1)
    summary = (
        zero_df.groupby(
            ["Kategoria_zera", "Month of absence", "Reason for absence", "Disciplinary failure"]
        )
        .size()
        .reset_index(name="Liczba_rekordow")
    )
    return summary


def build_categorical_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Buduje zestawienie liczności i udziałów procentowych zmiennych kategorycznych i binarnych."""
    rows = []
    total = len(df)
    for col in CATEGORICAL_COLS + BINARY_COLS:
        counts = df[col].value_counts().sort_index()
        label_map = LABEL_MAPS.get(col, {})
        for code, cnt in counts.items():
            rows.append({
                "Zmienna": col,
                "Kod": code,
                "Etykieta": label_map.get(code, str(code)),
                "Liczba": int(cnt),
                "Udzial_proc": round(100.0 * cnt / total, 2),
            })
    return pd.DataFrame(rows)


def build_employee_summary(df_valid: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Zlicza rekordy na pracownika oraz weryfikuje stałość cech osobowych w obrębie ID."""
    emp = (
        df_valid.groupby("ID")
        .agg(
            liczba_rekordow=(TARGET_COL, "count"),
            absencje_dodatnie=(TARGET_COL, lambda s: int((s > 0).sum())),
            zdarzenia_dyscyplinarne=("Disciplinary failure", "sum"),
            suma_godzin=(TARGET_COL, "sum"),
            srednia_h_dodatnich=(
                TARGET_COL,
                lambda s: round(float(s[s > 0].mean()), 2) if (s > 0).any() else 0.0,
            ),
            mediana_h_dodatnich=(
                TARGET_COL,
                lambda s: round(float(s[s > 0].median()), 2) if (s > 0).any() else 0.0,
            ),
        )
        .sort_values("liczba_rekordow", ascending=False)
    )

    varying_notes = []
    for col in EMPLOYEE_STATIC_COLS:
        if col not in df_valid.columns:
            continue
        nunq = df_valid.groupby("ID")[col].nunique()
        bad_ids = list(nunq[nunq > 1].index)
        if bad_ids:
            varying_notes.append(f"{col} (zmienne dla ID={bad_ids})")
    return emp, varying_notes


def analyze_duplicates(df_valid: pd.DataFrame) -> tuple[int, pd.DataFrame]:
    """Identyfikuje dokładne duplikaty wierszy w danych oczyszczonych z Month == 0."""
    n_exact_dups = int(df_valid.duplicated().sum())
    dup_rows = df_valid[df_valid.duplicated(keep=False)].copy()
    dup_summary = (
        dup_rows.groupby([
            "ID",
            "Reason for absence",
            "Month of absence",
            "Day of the week",
            "Work load Average/day",
            TARGET_COL,
        ])
        .size()
        .reset_index(name="Liczba_wystapien")
        .sort_values(["Liczba_wystapien", "ID"], ascending=[False, True])
    )
    dup_summary["Reason_name"] = dup_summary["Reason for absence"].map(REASON_NAMES)
    return n_exact_dups, dup_summary


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = load_raw_data()
    df_clean = clean_data(raw_df)
    df_pos = filter_absence_records(df_clean)

    # Dla EDA zachowujemy także Weight/Height w df_valid (bez Month == 0) do pełnych statystyk i korelacji
    df_valid = raw_df[raw_df["Month of absence"] != 0].copy()
    df_valid["Day_name"] = df_valid["Day of the week"].map(DAY_NAMES)
    df_valid["Reason_name"] = df_valid["Reason for absence"].map(REASON_NAMES)
    df_valid["Education_name"] = df_valid["Education"].map(EDUCATION_NAMES)

    print("=== PODSTAWOWE INFORMACJE ===")
    print(f"Surowy zbiór: {raw_df.shape[0]} wierszy, {raw_df.shape[1]} kolumn, {raw_df['ID'].nunique()} unikalnych ID")
    print(f"Braki danych (NaN): {raw_df.isnull().sum().sum()}")
    print(f"Po clean_data() (usunięcie Month == 0): {df_clean.shape[0]} wierszy, {df_clean['ID'].nunique()} unikalnych ID")
    print(f"Po odfiltrowaniu DF == 1 oraz czasu 0 h: {df_pos.shape[0]} wierszy, {df_pos['ID'].nunique()} unikalnych ID")

    # 1. Analiza rekordów z zerowym czasem absencji
    zero_summary = analyze_zero_hour_records(raw_df)
    zero_summary.to_csv(OUTPUT_DIR / "eda_rekordy_czas_zero.csv", index=False)
    print("\n=== REKORDY Z ZEROWYM CZASEM NIEOBECNOŚCI (44 w surowym zbiorze) ===")
    print(zero_summary.to_string(index=False))

    # 2. Analiza dokładnych duplikatów
    n_exact_dups, dup_summary = analyze_duplicates(df_valid)
    dup_summary.to_csv(OUTPUT_DIR / "eda_duplikaty.csv", index=False)
    print(f"\n=== DUPLIKATY WIERSZY ===")
    print(f"Liczba nadmiarowych duplikatów (duplicated().sum()): {n_exact_dups} (łącznie {df_valid.duplicated(keep=False).sum()} wierszy w grupach)")
    print("Głównie powtarzające się sesje fizjoterapii (27) i konsultacje (23, 28) w różnych tygodniach tego samego miesiąca (brak kolumny daty/tygodnia).")

    # 3. Rozdzielenie statystyk opisowych: wyłącznie kolumny liczbowe vs kategoryczne/binarne
    num_desc = df_valid[NUMERIC_COLS].describe().T[
        ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
    ]
    num_desc["skew"] = df_valid[NUMERIC_COLS].skew()
    num_desc.round(3).to_csv(OUTPUT_DIR / "eda_statystyki_liczbowe.csv")

    cat_stats = build_categorical_stats(df_valid)
    cat_stats.to_csv(OUTPUT_DIR / "eda_statystyki_kategoryczne.csv", index=False)

    # 4. Rozkład dyskretnych wartości celu oraz próg klasyfikacji > 8 h (absencje dodatnie)
    target_pos = df_pos[TARGET_COL]
    n_over_8h = int((target_pos > CLASSIFICATION_THRESHOLD_HOURS).sum())
    print("\n=== ROZKŁAD ZMIENNEJ CELU (ABSENCJE > 0 h, n=696) ===")
    print(f"Średnia: {target_pos.mean():.2f} h | Mediana: {target_pos.median():.1f} h | Max: {target_pos.max()} h | Skośność: {target_pos.skew():.2f}")
    print(f"Najczęstsze wartości [h]: {target_pos.value_counts().head(7).to_dict()}")
    print(f"Absencje > {CLASSIFICATION_THRESHOLD_HOURS} h (powyżej 1 dnia roboczego): {n_over_8h}/{len(target_pos)} ({100.0 * n_over_8h / len(target_pos):.1f}%)")

    # 5. Liczba rekordów na pracownika i stałość cech osobowych
    emp_summary, varying_notes = build_employee_summary(df_valid)
    emp_summary.to_csv(OUTPUT_DIR / "eda_rekordy_na_pracownika.csv")
    print("\n=== REKORDY NA PRACOWNIKA (ID) ===")
    print(
        f"Liczba rekordów na ID (w df_valid): min={emp_summary['liczba_rekordow'].min()}, "
        f"mediana={emp_summary['liczba_rekordow'].median():.1f}, max={emp_summary['liczba_rekordow'].max()}"
    )
    print(
        "Cechy osobowe są stałe w obrębie ID (poza pojedynczą zmianą profilu dla ID=29 między 2007 a 2010 r.): "
        + (", ".join(varying_notes) if varying_notes else "brak wyjątków")
    )

    # 6. Korelacje cech liczbowych (na absencjach > 0 h oraz dla wszystkich kolumn liczbowych)
    df_pos_full = df_valid[df_valid[TARGET_COL] > 0]
    corr_pearson = df_pos_full[NUMERIC_COLS].corr(method="pearson").round(3)
    corr_pearson.to_csv(OUTPUT_DIR / "eda_korelacje_numeryczne.csv")
    corr_spearman_target = (
        df_pos_full[NUMERIC_COLS].corr(method="spearman")[TARGET_COL].drop(TARGET_COL).sort_values()
    )
    print("\n=== KORELACJA SPEARMANA Z CZASEM ABSENCJI (absencje > 0 h) ===")
    print(corr_spearman_target.round(3).to_string())

    # 7. Weryfikacja mapowania miesięcy na kody Seasons oraz agregacje
    season_month_ct = pd.crosstab(df_valid["Month of absence"], df_valid["Seasons"])
    season_month_ct.to_csv(OUTPUT_DIR / "eda_miesiace_vs_seasons.csv")

    reasons_summary = (
        df_valid.groupby(["Reason for absence", "Reason_name"])[TARGET_COL]
        .agg(liczba_zdarzen="count", srednia_h="mean", mediana_h="median", suma_h="sum")
        .sort_values("suma_h", ascending=False)
    )
    reasons_summary.to_csv(OUTPUT_DIR / "eda_przyczyny_absencji.csv")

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

    # Wykres 1: Rozkład zmiennej celu (absencje dodatnie > 0 h)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(target_pos, bins=30, color="#2b5c8f", edgecolor="white")
    axes[0].axvline(target_pos.mean(), color="crimson", linestyle="--", label=f"Średnia: {target_pos.mean():.2f} h")
    axes[0].axvline(target_pos.median(), color="darkorange", linestyle="-.", label=f"Mediana: {target_pos.median():.1f} h")
    axes[0].set_title("Rozkład czasu absencji (> 0 h, n=696)")
    axes[0].set_xlabel("Czas absencji [h]")
    axes[0].set_ylabel("Liczba zdarzeń")
    axes[0].legend()

    top_vals = target_pos.value_counts().head(10).sort_index()
    axes[1].bar(top_vals.index.astype(str), top_vals.values, color="#4a9079")
    axes[1].set_title("Najczęstsze dyskretne wartości czasu absencji [h]")
    axes[1].set_xlabel("Czas absencji [h]")
    axes[1].set_ylabel("Liczba zdarzeń")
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

    # Wykres 4: Macierz korelacji cech liczbowych oraz liczba rekordów na pracownika
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    im = axes[0].imshow(corr_pearson.values, cmap="coolwarm", vmin=-1, vmax=1)
    axes[0].set_xticks(range(len(NUMERIC_COLS)))
    axes[0].set_yticks(range(len(NUMERIC_COLS)))
    short_labels = [c.replace("Distance from Residence to Work", "Distance").replace("Transportation expense", "Transport").replace("Absenteeism time in hours", "Absenteeism [h]").replace("Work load Average/day", "Workload/day") for c in NUMERIC_COLS]
    axes[0].set_xticklabels(short_labels, rotation=45, ha="right", fontsize=8)
    axes[0].set_yticklabels(short_labels, fontsize=8)
    axes[0].set_title("Korelacja Pearsona zmiennych liczbowych (absencje > 0 h)")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    emp_sorted = emp_summary.sort_values("liczba_rekordow", ascending=True)
    axes[1].barh(emp_sorted.index.astype(str), emp_sorted["liczba_rekordow"], color="#2b5c8f")
    axes[1].set_title("Liczba rekordów na pracownika (ID)")
    axes[1].set_xlabel("Liczba rekordów")
    axes[1].set_ylabel("ID pracownika")
    axes[1].tick_params(axis="y", labelsize=7)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "wykres_04_korelacje_i_pracownicy.png", dpi=150)
    plt.close()

    print("\nZapisano tabele i wykresy EDA w katalogu outputs/.")


if __name__ == "__main__":
    main()
