import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold

from src.config import (
    CLASSIFICATION_THRESHOLD_HOURS,
    DAY_NAMES,
    EDUCATION_NAMES,
    EMPLOYEE_STATIC_COLS,
    GROUP_COL,
    OUTPUT_DIR,
    RANDOM_STATE,
    REASON_NAMES,
    TARGET_COL,
)
from src.data_prep import clean_data, filter_absence_records, load_raw_data


def decode_feature_name(raw_name: str) -> str:
    """Zamienia zakodowaną nazwę cechy z ColumnTransformer na czytelny opis."""
    if raw_name.startswith("cat__Reason for absence_"):
        code = int(float(raw_name.split("_")[-1]))
        return f"Przyczyna ({code}): {REASON_NAMES.get(code, 'Nieznana')}"
    if raw_name.startswith("cat__Day of the week_"):
        code = int(float(raw_name.split("_")[-1]))
        return f"Dzień tygodnia ({code}): {DAY_NAMES.get(code, str(code))}"
    if raw_name.startswith("cat__Education_"):
        code = int(float(raw_name.split("_")[-1]))
        return f"Wykształcenie: {EDUCATION_NAMES.get(code, str(code))}"
    if raw_name.startswith("cat__Month of absence_"):
        code = int(float(raw_name.split("_")[-1]))
        return f"Miesiąc absencji: {code}"
    return raw_name.replace("num__", "")


def count_feature_support(raw_name: str, X_train: pd.DataFrame) -> int:
    """Zlicza obserwacje treningowe z aktywną kategorią (dla one-hot) lub niezerowym wsparciem."""
    if raw_name.startswith("cat__"):
        col_and_val = raw_name[len("cat__") :]
        col_name, val_str = col_and_val.rsplit("_", 1)
        val = float(val_str)
        return int((X_train[col_name].astype(float) == val).sum())
    return int(len(X_train))


def compute_cv_permutation_importance(
    base_pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    scoring: str,
    n_splits: int = 5,
    n_repeats: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Liczy permutation importance na foldach walidacyjnych GroupKFold (wszyscy pracownicy)."""
    gkf = GroupKFold(n_splits=n_splits)
    all_importances = []
    for fold_idx, (tr_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
        model = clone(base_pipeline)
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        perm = permutation_importance(
            model,
            X.iloc[val_idx],
            y.iloc[val_idx],
            n_repeats=n_repeats,
            random_state=RANDOM_STATE + fold_idx,
            scoring=scoring,
        )
        all_importances.append(perm.importances)

    # Kształt: (n_features, n_splits * n_repeats)
    stacked = np.concatenate(all_importances, axis=1)
    return stacked.mean(axis=1), stacked.std(axis=1)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_model = filter_absence_records(clean_data(load_raw_data()))

    # Wczytanie zapisanego podziału z 02_modele.py zamiast ponownego losowania
    split_payload = joblib.load(OUTPUT_DIR / "podzial_danych.joblib")
    assert len(df_model) == split_payload["n_rows"], (
        "Niezgodność liczby rekordów względem zapisanego podziału!"
    )

    train_idx = split_payload["train_idx"]
    test_idx = split_payload["test_idx"]

    X = df_model.drop(columns=[TARGET_COL, GROUP_COL])
    y = df_model[TARGET_COL]
    groups = df_model[GROUP_COL]

    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
    groups_train, groups_test = groups.iloc[train_idx].copy(), groups.iloc[test_idx].copy()

    assert set(groups_train).isdisjoint(set(groups_test)), "Wykryto wspólne ID w train i test!"
    assert sorted(groups_train.unique().tolist()) == split_payload["train_ids"]
    assert sorted(groups_test.unique().tolist()) == split_payload["test_ids"]

    pipelines = joblib.load(OUTPUT_DIR / "wytrenowane_modele.joblib")
    cls_pipelines = joblib.load(OUTPUT_DIR / "wytrenowane_modele_klasyfikacja.joblib")

    # 1. Diagnostyka reszt: Q-Q tylko dla modelu liniowego Ridge, dla drzewa/boostingu y_true vs y_pred
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    ridge_pipe = pipelines["Ridge_Log1p"]
    y_pred_ridge = ridge_pipe.predict(X_test)
    residuals_ridge = y_test - y_pred_ridge

    axes[0, 0].scatter(y_pred_ridge, residuals_ridge, alpha=0.65, color="#2b5c8f")
    axes[0, 0].axhline(0, color="crimson", linestyle="--")
    axes[0, 0].set_title("Ridge_Log1p: Reszty vs Predykcja (zbiór testowy)")
    axes[0, 0].set_xlabel("Wartość przewidywana [h]")
    axes[0, 0].set_ylabel("Reszta (y_true - y_pred) [h]")

    stats.probplot(residuals_ridge, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title("Ridge_Log1p: Wykres Q-Q reszt (do wnioskowania, nie predykcji)")

    tree_model_name = "HistGB_MAE"
    tree_pipe = pipelines[tree_model_name]
    y_pred_tree = tree_pipe.predict(X_test)
    residuals_tree = y_test - y_pred_tree

    axes[1, 0].scatter(y_pred_tree, residuals_tree, alpha=0.65, color="#4a9079")
    axes[1, 0].axhline(0, color="crimson", linestyle="--")
    axes[1, 0].set_title(f"{tree_model_name}: Reszty vs Predykcja (zbiór testowy)")
    axes[1, 0].set_xlabel("Wartość przewidywana [h]")
    axes[1, 0].set_ylabel("Reszta (y_true - y_pred) [h]")

    max_lim = max(float(y_test.max()), float(y_pred_tree.max())) + 5
    axes[1, 1].scatter(y_test, y_pred_tree, alpha=0.65, color="#4a9079")
    axes[1, 1].plot([0, max_lim], [0, max_lim], color="crimson", linestyle="--", label="y_pred = y_true")
    axes[1, 1].set_title(
        f"{tree_model_name}: Rzeczywiste vs Przewidywane\n(brak założenia normalności reszt)",
        fontsize=11,
    )
    axes[1, 1].set_xlabel("Wartość rzeczywista [h]")
    axes[1, 1].set_ylabel("Wartość przewidywana [h]")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "wykres_05_diagnostyka_reszt.png", dpi=150)
    plt.close()

    print("=== DIAGNOSTYKA RESZT ===")
    print(
        "Uwaga: wykres Q-Q zamieszczono wyłącznie dla modelu liniowego (Ridge_Log1p) — "
        "normalność reszt ma znaczenie przy wnioskowaniu statystycznym (przedziały ufności/testy), "
        "nie dla samej dokładności predykcji punktowej. Dla modeli drzewiastych/boostingowych "
        "normalność reszt nie jest założeniem modelu."
    )

    # 2. Analiza największych błędów predykcji na zbiorze testowym (dla najlepszego modelu L1)
    best_l1_name = "Quantile_Mediana"
    best_l1_pipe = pipelines[best_l1_name]
    y_pred_best = best_l1_pipe.predict(X_test)
    errors_df = X_test.copy()
    errors_df["ID_pracownika"] = groups_test.values
    errors_df["Reason_name"] = errors_df["Reason for absence"].map(REASON_NAMES)
    errors_df["y_true"] = y_test
    errors_df["y_pred"] = np.round(y_pred_best, 2)
    errors_df["blad_bezwzgledny"] = np.round(np.abs(y_test - y_pred_best), 2)
    top_errors = errors_df.sort_values("blad_bezwzgledny", ascending=False).head(10)
    top_errors.to_csv(OUTPUT_DIR / "analiza_bledow_top10.csv", index=False)

    print(f"\n=== TOP 10 NAJWIĘKSZYCH BŁĘDÓW PREDYKCJI ({best_l1_name}, zbiór testowy) ===")
    print(
        top_errors[
            ["ID_pracownika", "Reason_name", "Month of absence", "Age", "y_true", "y_pred", "blad_bezwzgledny"]
        ].to_string(index=False)
    )

    # 3. Istotność cech metodą Permutation Importance liczona na 5 foldach GroupKFold
    # (zamiast niestabilnego szacunku wyłącznie na 7 pracownikach ze zbioru testowego)
    reg_imp_models = ["Ridge_Log1p", "Quantile_Mediana", "Las_Losowy_Log1p", "HistGB_MAE"]
    imp_data = {
        "Cecha": X.columns,
        "Typ_cechy": [
            "Osobowa (stała/pracownik)" if col in EMPLOYEE_STATIC_COLS else "Zdarzeniowa"
            for col in X.columns
        ],
    }
    for m_name in reg_imp_models:
        mean_imp, std_imp = compute_cv_permutation_importance(
            pipelines[m_name],
            X,
            y,
            groups,
            scoring="neg_mean_absolute_error",
            n_splits=5,
            n_repeats=20,
        )
        imp_data[f"{m_name}_MAE_wzrost_mean"] = np.round(mean_imp, 4)
        imp_data[f"{m_name}_MAE_wzrost_std"] = np.round(std_imp, 4)

    imp_df = pd.DataFrame(imp_data).sort_values("Quantile_Mediana_MAE_wzrost_mean", ascending=False)
    imp_df.to_csv(OUTPUT_DIR / "istotnosc_cech_permutation.csv", index=False)

    print("\n=== PERMUTATION IMPORTANCE (5-fold GroupKFold, wszystkie 33 ID, spadek MAE [h]) ===")
    print(
        imp_df[
            [
                "Cecha",
                "Typ_cechy",
                "Quantile_Mediana_MAE_wzrost_mean",
                "Ridge_Log1p_MAE_wzrost_mean",
                "Las_Losowy_Log1p_MAE_wzrost_mean",
                "HistGB_MAE_MAE_wzrost_mean",
            ]
        ].to_string(index=False)
    )
    print(
        "Uwaga: cechy osobowe są praktycznie stałe dla danego ID, więc informacja o nich pochodzi "
        f"zaledwie z {groups.nunique()} unikalnych pracowników — wnioski o ich wpływie wymagają ostrożności."
    )

    # Istotność cech dla klasyfikacji (> 8 h)
    y_cls = (y > CLASSIFICATION_THRESHOLD_HOURS).astype(int)
    cls_imp_data = {"Cecha": X.columns, "Typ_cechy": imp_data["Typ_cechy"]}
    for c_name in ["Regresja_Logistyczna", "Las_Losowy_Klasyfikator"]:
        mean_imp, std_imp = compute_cv_permutation_importance(
            cls_pipelines[c_name],
            X,
            y_cls,
            groups,
            scoring="roc_auc",
            n_splits=5,
            n_repeats=20,
        )
        cls_imp_data[f"{c_name}_ROCAUC_spadek_mean"] = np.round(mean_imp, 4)
        cls_imp_data[f"{c_name}_ROCAUC_spadek_std"] = np.round(std_imp, 4)
    cls_imp_df = pd.DataFrame(cls_imp_data).sort_values(
        "Las_Losowy_Klasyfikator_ROCAUC_spadek_mean", ascending=False
    )
    cls_imp_df.to_csv(OUTPUT_DIR / "istotnosc_cech_klasyfikacja.csv", index=False)

    # Wykres 6: Top 10 cech wg Permutation Importance (GroupKFold CV)
    top10_q = imp_df.head(10).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    axes[0].barh(
        top10_q["Cecha"],
        top10_q["Quantile_Mediana_MAE_wzrost_mean"],
        xerr=top10_q["Quantile_Mediana_MAE_wzrost_std"],
        color="#2b5c8f",
    )
    axes[0].axvline(0, color="black", linewidth=0.8)
    axes[0].set_title("Quantile_Mediana: Permutation Importance\n(5-fold GroupKFold)", fontsize=11)
    axes[0].set_xlabel("Średni wzrost błędu MAE po permutacji [h]")

    top10_rf = imp_df.sort_values("Las_Losowy_Log1p_MAE_wzrost_mean", ascending=False).head(10).iloc[::-1]
    axes[1].barh(
        top10_rf["Cecha"],
        top10_rf["Las_Losowy_Log1p_MAE_wzrost_mean"],
        xerr=top10_rf["Las_Losowy_Log1p_MAE_wzrost_std"],
        color="#4a9079",
    )
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title("Las_Losowy_Log1p: Permutation Importance\n(5-fold GroupKFold)", fontsize=11)
    axes[1].set_xlabel("Średni wzrost błędu MAE po permutacji [h]")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "wykres_06_istotnosc_cech.png", dpi=150)
    plt.close()

    # 4. Współczynniki Ridge (skala log1p oraz surowa skala godzinowa) z liczbą obserwacji treningowych
    feature_names = ridge_pipe.named_steps["preprocessor"].get_feature_names_out()
    coefs_log1p = ridge_pipe.named_steps["model"].regressor_.coef_
    coefs_mse = pipelines["Ridge_MSE"].named_steps["model"].coef_
    support_counts = [count_feature_support(f, X_train) for f in feature_names]

    coef_df = pd.DataFrame({
        "Cecha_zakodowana": feature_names,
        "Opis_czytelny": [decode_feature_name(f) for f in feature_names],
        "Liczba_obserwacji_train": support_counts,
        "Wspolczynnik_Ridge_Log1p": np.round(coefs_log1p, 4),
        "Wspolczynnik_Ridge_MSE_h": np.round(coefs_mse, 4),
    })
    coef_df["Wartosc_bezwzgledna_Log1p"] = coef_df["Wspolczynnik_Ridge_Log1p"].abs()
    coef_df = coef_df.sort_values("Wartosc_bezwzgledna_Log1p", ascending=False).drop(
        columns=["Wartosc_bezwzgledna_Log1p"]
    )
    coef_df.to_csv(OUTPUT_DIR / "wspolczynniki_ridge.csv", index=False)

    print("\n=== TOP 10 WSPÓŁCZYNNIKÓW RIDGE (NIE INTERPRETOWAĆ PRZYCZYNOWO) ===")
    print(coef_df.head(10).to_string(index=False))
    print(
        "Uwaga: współczynników dla rzadkich kodów przyczyn (mała Liczba_obserwacji_train) "
        "nie należy interpretować jako stabilnych efektów ani zależności przyczynowych."
    )


if __name__ == "__main__":
    main()
