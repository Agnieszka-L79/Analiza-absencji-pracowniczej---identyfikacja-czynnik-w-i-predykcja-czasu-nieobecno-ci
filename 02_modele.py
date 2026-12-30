import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, QuantileRegressor, Ridge, TweedieRegressor
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.config import CLASSIFICATION_THRESHOLD_HOURS, GROUP_COL, OUTPUT_DIR, RANDOM_STATE, TARGET_COL
from src.data_prep import (
    build_preprocessor,
    clean_data,
    filter_absence_records,
    get_group_split_indices,
    infer_chronological_year,
    load_raw_data,
)


def build_regression_specs() -> dict[str, tuple[object, dict]]:
    """Definiuje modele regresji oraz siatki hiperparametrów do strojenia przez GridSearchCV."""
    # Uwaga dot. Ridge: współliniowość w regresji liniowej wynika z pełnego kodowania one-hot
    # bez usuwania kategorii bazowej przy jednoczesnym wyrazie wolnym (pułapka zmiennych zero-jedynkowych).
    # Regularyzacja L2 w Ridge stabilizuje estymację przy zachowaniu handle_unknown="ignore".
    return {
        "Baseline_Srednia": (DummyRegressor(strategy="mean"), {}),
        "Baseline_Mediana": (DummyRegressor(strategy="median"), {}),
        "Ridge_MSE": (
            Ridge(random_state=RANDOM_STATE),
            {"model__alpha": [1.0, 10.0, 30.0, 100.0]},
        ),
        "Ridge_Log1p": (
            TransformedTargetRegressor(
                regressor=Ridge(random_state=RANDOM_STATE),
                func=np.log1p,
                inverse_func=np.expm1,
            ),
            {"model__regressor__alpha": [1.0, 10.0, 30.0, 100.0]},
        ),
        "Quantile_Mediana": (
            QuantileRegressor(quantile=0.5),
            {"model__alpha": [0.005, 0.01, 0.05, 0.1, 0.5]},
        ),
        "Tweedie": (
            TweedieRegressor(power=1.5, max_iter=1000),
            {"model__alpha": [1.0, 10.0, 30.0]},
        ),
        "Drzewo_MAE": (
            DecisionTreeRegressor(criterion="absolute_error", random_state=RANDOM_STATE),
            {"model__max_depth": [3, 4, 5], "model__min_samples_leaf": [8, 15]},
        ),
        "Las_Losowy_MSE": (
            RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1),
            {"model__max_depth": [4, 6], "model__min_samples_leaf": [6, 12]},
        ),
        "Las_Losowy_Log1p": (
            TransformedTargetRegressor(
                regressor=RandomForestRegressor(
                    n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1
                ),
                func=np.log1p,
                inverse_func=np.expm1,
            ),
            {"model__regressor__max_depth": [4, 6], "model__regressor__min_samples_leaf": [6, 12]},
        ),
        "HistGB_MAE": (
            HistGradientBoostingRegressor(
                loss="absolute_error", learning_rate=0.05, max_iter=80, random_state=RANDOM_STATE
            ),
            {"model__max_depth": [3, 4], "model__min_samples_leaf": [12, 20]},
        ),
    }


def build_classification_specs() -> dict[str, tuple[object, dict]]:
    """Definiuje modele klasyfikacji binarnej (> 8 h vs <= 8 h) i siatki hiperparametrów."""
    return {
        "Dummy_Najczestsza": (DummyClassifier(strategy="most_frequent"), {}),
        "Regresja_Logistyczna": (
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
            {"model__C": [0.1, 0.5, 1.0, 5.0]},
        ),
        "Las_Losowy_Klasyfikator": (
            RandomForestClassifier(
                n_estimators=150, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
            ),
            {"model__max_depth": [4, 6], "model__min_samples_leaf": [6, 12]},
        ),
        "HistGB_Klasyfikator": (
            HistGradientBoostingClassifier(
                class_weight="balanced", learning_rate=0.05, max_iter=80, random_state=RANDOM_STATE
            ),
            {"model__max_depth": [3, 4], "model__min_samples_leaf": [12, 20]},
        ),
    }


def fit_with_group_gridsearch(
    estimator, param_grid: dict, X_tr, y_tr, groups_tr, scoring: str, n_splits: int = 5
):
    """Dostraja hiperparametry wyłącznie na zbiorze treningowym za pomocą GroupKFold."""
    pipe = Pipeline([
        ("preprocessor", build_preprocessor(list(X_tr.columns))),
        ("model", estimator),
    ])
    if not param_grid:
        pipe.fit(X_tr, y_tr)
        return pipe, {}

    n_unique_groups = int(groups_tr.nunique())
    inner_cv = GroupKFold(n_splits=min(n_splits, n_unique_groups))
    gs = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=inner_cv,
        scoring=scoring,
        n_jobs=-1,
    )
    gs.fit(X_tr, y_tr, groups=groups_tr)
    return gs.best_estimator_, gs.best_params_


def evaluate_repeated_group_regression(
    X: pd.DataFrame, y: pd.Series, groups: pd.Series, specs: dict, n_repeats: int = 20
) -> pd.DataFrame:
    """Zagnieżdżona powtarzana walidacja grupowa (20x GroupShuffleSplit + wewnętrzny GroupKFold)."""
    outer_cv = GroupShuffleSplit(n_splits=n_repeats, test_size=0.2, random_state=RANDOM_STATE)
    splits = list(outer_cv.split(X, y, groups=groups))

    # Zapamiętujemy MAE mediany bazowej na każdym podziale, by zliczać wygrane (X/20)
    per_split_mae = {}
    rows = []

    for name, (estimator, grid) in specs.items():
        maes, rmses, r2s = [], [], []
        for tr_idx, te_idx in splits:
            model, _ = fit_with_group_gridsearch(
                estimator,
                grid,
                X.iloc[tr_idx],
                y.iloc[tr_idx],
                groups.iloc[tr_idx],
                scoring="neg_mean_absolute_error",
                n_splits=4,
            )
            pred = model.predict(X.iloc[te_idx])
            maes.append(mean_absolute_error(y.iloc[te_idx], pred))
            rmses.append(root_mean_squared_error(y.iloc[te_idx], pred))
            r2s.append(r2_score(y.iloc[te_idx], pred))

        per_split_mae[name] = np.array(maes)
        rows.append({
            "Model": name,
            "CV_MAE_mean": round(float(np.mean(maes)), 3),
            "CV_MAE_std": round(float(np.std(maes)), 3),
            "CV_RMSE_mean": round(float(np.mean(rmses)), 3),
            "CV_RMSE_std": round(float(np.std(rmses)), 3),
            "CV_R2_mean": round(float(np.mean(r2s)), 3),
            "CV_R2_std": round(float(np.std(r2s)), 3),
        })

    baseline_maes = per_split_mae["Baseline_Mediana"]
    for row in rows:
        name = row["Model"]
        wins = int(np.sum(per_split_mae[name] < baseline_maes))
        row["Lepszy_od_Median_MAE"] = f"{wins}/{n_repeats}"

    return pd.DataFrame(rows)


def evaluate_repeated_group_classification(
    X: pd.DataFrame, y_cls: pd.Series, groups: pd.Series, specs: dict, n_repeats: int = 20
) -> pd.DataFrame:
    """Zagnieżdżona powtarzana walidacja grupowa klasyfikacji binarnej (> 8 h vs <= 8 h)."""
    outer_cv = GroupShuffleSplit(n_splits=n_repeats, test_size=0.2, random_state=RANDOM_STATE)
    splits = list(outer_cv.split(X, y_cls, groups=groups))
    rows = []

    for name, (estimator, grid) in specs.items():
        rocs, prs, bal_accs, f1s = [], [], [], []
        for tr_idx, te_idx in splits:
            model, _ = fit_with_group_gridsearch(
                estimator,
                grid,
                X.iloc[tr_idx],
                y_cls.iloc[tr_idx],
                groups.iloc[tr_idx],
                scoring="roc_auc",
                n_splits=4,
            )
            y_te = y_cls.iloc[te_idx]
            pred_label = model.predict(X.iloc[te_idx])
            if hasattr(model, "predict_proba"):
                pred_prob = model.predict_proba(X.iloc[te_idx])[:, 1]
            else:
                pred_prob = pred_label.astype(float)

            # Zabezpieczenie na wypadek jednej klasy w małym foldzie testowym
            if y_te.nunique() > 1:
                rocs.append(roc_auc_score(y_te, pred_prob))
                prs.append(average_precision_score(y_te, pred_prob))
            bal_accs.append(balanced_accuracy_score(y_te, pred_label))
            f1s.append(f1_score(y_te, pred_label, zero_division=0))

        rows.append({
            "Model": name,
            "CV_ROC_AUC_mean": round(float(np.mean(rocs)), 3),
            "CV_ROC_AUC_std": round(float(np.std(rocs)), 3),
            "CV_PR_AUC_mean": round(float(np.mean(prs)), 3),
            "CV_PR_AUC_std": round(float(np.std(prs)), 3),
            "CV_BalAcc_mean": round(float(np.mean(bal_accs)), 3),
            "CV_F1_mean": round(float(np.mean(f1s)), 3),
        })
    return pd.DataFrame(rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = load_raw_data()
    df_clean = clean_data(raw_df)
    # Odtwarzamy rok kalendarzowy przed filtrowaniem DF==1, by zachować ciągłość przejść 12->1
    df_clean["Inferred_Year"] = infer_chronological_year(df_clean)

    df_model_with_year = filter_absence_records(df_clean)
    inferred_years = df_model_with_year.pop("Inferred_Year")
    df_model = df_model_with_year

    print("=== ZAKRES DANYCH DO MODELOWANIA ===")
    print(f"Surowe dane: {len(raw_df)} -> po clean_data() (Month != 0): {len(df_clean)}")
    print(
        f"Po wyłączeniu zdarzeń dyscyplinarnych (40) i 0 h (1): {len(df_model)} rekordów "
        f"({df_model[GROUP_COL].nunique()} pracowników)"
    )
    print(
        "Moment predykcji: moment rozpoczęcia/zgłoszenia nieobecności "
        "(znana jest kategoria przyczyny Reason for absence)."
    )

    X = df_model.drop(columns=[TARGET_COL, GROUP_COL])
    y = df_model[TARGET_COL]
    groups = df_model[GROUP_COL]
    y_cls = (y > CLASSIFICATION_THRESHOLD_HOURS).astype(int)

    # 1. Główna ocena regresji: zagnieżdżona powtarzana walidacja grupowa (20x GroupShuffleSplit)
    reg_specs = build_regression_specs()
    cv_reg_df = evaluate_repeated_group_regression(X, y, groups, reg_specs, n_repeats=20)

    # 2. Uzupełniający zbiór testowy (80/20 po ID) + zapis indeksów/ID podziału dla skryptu 03
    train_idx, test_idx = get_group_split_indices(df_model, test_size=0.2, random_state=RANDOM_STATE)
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
    groups_train, groups_test = groups.iloc[train_idx].copy(), groups.iloc[test_idx].copy()

    print(f"\nUzupełniający podział train/test (80/20 po ID):")
    print(f"  Train: {len(X_train)} wierszy ({groups_train.nunique()} pracowników)")
    print(f"  Test:  {len(X_test)} wierszy ({groups_test.nunique()} pracowników)")

    split_payload = {
        "train_idx": train_idx,
        "test_idx": test_idx,
        "train_ids": sorted(groups_train.unique().tolist()),
        "test_ids": sorted(groups_test.unique().tolist()),
        "n_rows": len(df_model),
        "feature_columns": list(X.columns),
    }
    joblib.dump(split_payload, OUTPUT_DIR / "podzial_danych.joblib")

    trained_pipelines = {}
    tuned_params_rows = []
    holdout_metrics = []

    for name, (estimator, grid) in reg_specs.items():
        best_pipe, best_params = fit_with_group_gridsearch(
            estimator,
            grid,
            X_train,
            y_train,
            groups_train,
            scoring="neg_mean_absolute_error",
            n_splits=5,
        )
        trained_pipelines[name] = best_pipe
        y_pred = best_pipe.predict(X_test)
        holdout_metrics.append({
            "Model": name,
            "Test_MAE": round(float(mean_absolute_error(y_test, y_pred)), 3),
            "Test_RMSE": round(float(root_mean_squared_error(y_test, y_pred)), 3),
            "Test_R2": round(float(r2_score(y_test, y_pred)), 3),
        })
        tuned_params_rows.append({
            "Zadanie": "Regresja",
            "Model": name,
            "Najlepsze_hiperparametry": str(best_params) if best_params else "brak (model bazowy)",
        })

    reg_summary = cv_reg_df.merge(pd.DataFrame(holdout_metrics), on="Model")
    reg_summary.to_csv(OUTPUT_DIR / "wyniki_porownanie_modeli.csv", index=False)
    joblib.dump(trained_pipelines, OUTPUT_DIR / "wytrenowane_modele.joblib")

    print("\n=== GŁÓWNE WYNIKI REGRESJI: 20x POWTARZANA WALIDACJA GRUPOWA + TEST UZUPEŁNIAJĄCY ===")
    print(reg_summary.to_string(index=False))

    # 3. Walidacja czasowa: trening 2007-2009, test 2010 (wspólni pracownicy w kolejnych okresach)
    train_mask_t = inferred_years < 2010
    test_mask_t = inferred_years == 2010
    X_tr_t, y_tr_t, g_tr_t = X[train_mask_t], y[train_mask_t], groups[train_mask_t]
    X_te_t, y_te_t = X[test_mask_t], y[test_mask_t]

    temporal_rows = []
    for name, (estimator, grid) in reg_specs.items():
        best_pipe, _ = fit_with_group_gridsearch(
            estimator,
            grid,
            X_tr_t,
            y_tr_t,
            g_tr_t,
            scoring="neg_mean_absolute_error",
            n_splits=5,
        )
        pred_t = best_pipe.predict(X_te_t)
        temporal_rows.append({
            "Model": name,
            "Temporal_Train_n": int(len(X_tr_t)),
            "Temporal_Test_n": int(len(X_te_t)),
            "Temporal_Test_MAE": round(float(mean_absolute_error(y_te_t, pred_t)), 3),
            "Temporal_Test_RMSE": round(float(root_mean_squared_error(y_te_t, pred_t)), 3),
            "Temporal_Test_R2": round(float(r2_score(y_te_t, pred_t)), 3),
        })

    temporal_df = pd.DataFrame(temporal_rows)
    temporal_df.to_csv(OUTPUT_DIR / "wyniki_walidacja_czasowa.csv", index=False)
    print(
        f"\n=== WALIDACJA CZASOWA (2007-2009: n={len(X_tr_t)} -> 2010: n={len(X_te_t)}) ==="
    )
    print(temporal_df.to_string(index=False))

    # 4. Alternatywne sformułowanie: klasyfikacja binarna (> 8 h, tj. powyżej 1 dnia roboczego)
    cls_specs = build_classification_specs()
    cv_cls_df = evaluate_repeated_group_classification(X, y_cls, groups, cls_specs, n_repeats=20)

    y_cls_train, y_cls_test = y_cls.iloc[train_idx], y_cls.iloc[test_idx]
    trained_cls_pipelines = {}
    cls_holdout_rows = []
    for name, (estimator, grid) in cls_specs.items():
        best_cls, best_params = fit_with_group_gridsearch(
            estimator,
            grid,
            X_train,
            y_cls_train,
            groups_train,
            scoring="roc_auc",
            n_splits=5,
        )
        trained_cls_pipelines[name] = best_cls
        pred_lbl = best_cls.predict(X_test)
        pred_pr = (
            best_cls.predict_proba(X_test)[:, 1]
            if hasattr(best_cls, "predict_proba")
            else pred_lbl.astype(float)
        )
        cls_holdout_rows.append({
            "Model": name,
            "Test_ROC_AUC": round(float(roc_auc_score(y_cls_test, pred_pr)), 3),
            "Test_PR_AUC": round(float(average_precision_score(y_cls_test, pred_pr)), 3),
            "Test_BalAcc": round(float(balanced_accuracy_score(y_cls_test, pred_lbl)), 3),
            "Test_F1": round(float(f1_score(y_cls_test, pred_lbl, zero_division=0)), 3),
        })
        tuned_params_rows.append({
            "Zadanie": "Klasyfikacja > 8 h",
            "Model": name,
            "Najlepsze_hiperparametry": str(best_params) if best_params else "brak (model bazowy)",
        })

    cls_summary = cv_cls_df.merge(pd.DataFrame(cls_holdout_rows), on="Model")
    cls_summary.to_csv(OUTPUT_DIR / "wyniki_klasyfikacja.csv", index=False)
    joblib.dump(trained_cls_pipelines, OUTPUT_DIR / "wytrenowane_modele_klasyfikacja.joblib")
    pd.DataFrame(tuned_params_rows).to_csv(OUTPUT_DIR / "dobrane_hiperparametry.csv", index=False)

    print("\n=== KLASYFIKACJA BINARNA (> 8 h, tj. nieobecność wielodniowa: 9.1% zdarzeń) ===")
    print(cls_summary.to_string(index=False))


if __name__ == "__main__":
    main()
