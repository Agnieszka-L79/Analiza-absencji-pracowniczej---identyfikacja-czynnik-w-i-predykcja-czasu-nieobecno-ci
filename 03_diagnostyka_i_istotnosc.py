import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.inspection import permutation_importance

from src.config import OUTPUT_DIR, RANDOM_STATE, REASON_NAMES
from src.data_prep import clean_data, load_raw_data, split_group_data


def decode_feature_name(raw_name: str) -> str:
    if raw_name.startswith("cat__Reason for absence_"):
        code = int(float(raw_name.split("_")[-1]))
        return f"Przyczyna ({code}): {REASON_NAMES.get(code, 'Nieznana')}"
    return raw_name


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = clean_data(load_raw_data())
    X_train, X_test, y_train, y_test, _, _ = split_group_data(df)
    pipelines = joblib.load(OUTPUT_DIR / "wytrenowane_modele.joblib")

    # 1. Diagnostyka reszt dla modelu liniowego Ridge oraz Lasu Losowego
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    diag_models = ["Regresja_Liniowa_Ridge", "Las_Losowy"]

    for row_idx, model_name in enumerate(diag_models):
        pipe = pipelines[model_name]
        y_pred = pipe.predict(X_test)
        residuals = y_test - y_pred

        axes[row_idx, 0].scatter(y_pred, residuals, alpha=0.65, color="#2b5c8f")
        axes[row_idx, 0].axhline(0, color="crimson", linestyle="--")
        axes[row_idx, 0].set_title(f"{model_name}: Reszty vs Predykcja")
        axes[row_idx, 0].set_xlabel("Wartość przewidywana [h]")
        axes[row_idx, 0].set_ylabel("Reszta (y_true - y_pred) [h]")

        stats.probplot(residuals, dist="norm", plot=axes[row_idx, 1])
        axes[row_idx, 1].set_title(f"{model_name}: Wykres Q-Q reszt")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "wykres_04_diagnostyka_reszt.png", dpi=150)
    plt.close()

    # 2. Analiza największych błędów predykcji na zbiorze testowym (Ridge)
    ridge_pipe = pipelines["Regresja_Liniowa_Ridge"]
    y_pred_ridge = ridge_pipe.predict(X_test)
    errors_df = X_test.copy()
    errors_df["Reason_name"] = errors_df["Reason for absence"].map(REASON_NAMES)
    errors_df["y_true"] = y_test
    errors_df["y_pred"] = np.round(y_pred_ridge, 2)
    errors_df["blad_bezwzgledny"] = np.round(np.abs(y_test - y_pred_ridge), 2)
    top_errors = errors_df.sort_values("blad_bezwzgledny", ascending=False).head(10)
    top_errors.to_csv(OUTPUT_DIR / "analiza_bledow_top10.csv", index=False)

    print("=== TOP 10 NAJWIĘKSZYCH BŁĘDÓW PREDYKCJI (RIDGE) ===")
    print(
        top_errors[
            ["Reason_name", "Month of absence", "Age", "y_true", "y_pred", "blad_bezwzgledny"]
        ].to_string(index=False)
    )

    # 3. Istotność cech metodą Permutation Importance
    perm_ridge = permutation_importance(
        ridge_pipe,
        X_test,
        y_test,
        n_repeats=30,
        random_state=RANDOM_STATE,
        scoring="neg_mean_absolute_error",
    )
    perm_rf = permutation_importance(
        pipelines["Las_Losowy"],
        X_test,
        y_test,
        n_repeats=30,
        random_state=RANDOM_STATE,
        scoring="neg_mean_absolute_error",
    )

    imp_df = pd.DataFrame({
        "Cecha": X_test.columns,
        "Ridge_MAE_wzrost_mean": np.round(perm_ridge.importances_mean, 4),
        "Ridge_MAE_wzrost_std": np.round(perm_ridge.importances_std, 4),
        "RF_MAE_wzrost_mean": np.round(perm_rf.importances_mean, 4),
        "RF_MAE_wzrost_std": np.round(perm_rf.importances_std, 4),
    }).sort_values("Ridge_MAE_wzrost_mean", ascending=False)
    imp_df.to_csv(OUTPUT_DIR / "istotnosc_cech_permutation.csv", index=False)

    # Wykres 5: Top 10 cech wg Permutation Importance
    top10_imp = imp_df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(top10_imp["Cecha"], top10_imp["Ridge_MAE_wzrost_mean"], xerr=top10_imp["Ridge_MAE_wzrost_std"], color="#2b5c8f")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Top 10 cech wg Permutation Importance (Regresja Ridge)")
    ax.set_xlabel("Średni wzrost błędu MAE po permutacji cechy [h]")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "wykres_05_istotnosc_cech.png", dpi=150)
    plt.close()

    # 4. Współczynniki regresji Ridge z czytelnymi opisami kodów ICD/pozamedycznych
    feature_names = ridge_pipe.named_steps["preprocessor"].get_feature_names_out()
    coefs = ridge_pipe.named_steps["model"].coef_
    coef_df = pd.DataFrame({
        "Cecha_zakodowana": feature_names,
        "Opis_czytelny": [decode_feature_name(f) for f in feature_names],
        "Wspolczynnik": np.round(coefs, 4),
    })
    coef_df["Wartosc_bezwzgledna"] = coef_df["Wspolczynnik"].abs()
    coef_df = coef_df.sort_values("Wartosc_bezwzgledna", ascending=False).drop(columns=["Wartosc_bezwzgledna"])
    coef_df.to_csv(OUTPUT_DIR / "wspolczynniki_ridge.csv", index=False)


if __name__ == "__main__":
    main()