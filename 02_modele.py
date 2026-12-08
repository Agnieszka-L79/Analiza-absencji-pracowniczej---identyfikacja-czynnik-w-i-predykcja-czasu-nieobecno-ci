import joblib
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.config import OUTPUT_DIR, RANDOM_STATE
from src.data_prep import build_preprocessor, clean_data, load_raw_data, split_group_data


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = clean_data(load_raw_data())
    X_train, X_test, y_train, y_test, groups_train, groups_test = split_group_data(df)

    print(f"Zbiór treningowy: {X_train.shape[0]} wierszy ({groups_train.nunique()} pracowników)")
    print(f"Zbiór testowy:    {X_test.shape[0]} wierszy ({groups_test.nunique()} pracowników)")

    preprocessor = build_preprocessor(list(X_train.columns))

    # Regresja liniowa wymaga regularyzacji (Ridge) z uwagi na współliniowość kodowania One-Hot
    # w małych grupach pracowników podczas walidacji krzyżowej
    models = {
        "Baseline_Srednia": DummyRegressor(strategy="mean"),
        "Baseline_Mediana": DummyRegressor(strategy="median"),
        "Regresja_Liniowa_Ridge": Ridge(alpha=10.0, random_state=RANDOM_STATE),
        "Drzewo_Regresyjne": DecisionTreeRegressor(
            max_depth=4, min_samples_leaf=10, random_state=RANDOM_STATE
        ),
        "Las_Losowy": RandomForestRegressor(
            n_estimators=200, max_depth=6, min_samples_leaf=8, random_state=RANDOM_STATE
        ),
    }

    gkf = GroupKFold(n_splits=5)
    scoring = {
        "MAE": "neg_mean_absolute_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2",
    }

    results = []
    trained_pipelines = {}

    for name, estimator in models.items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator),
        ])

        cv_scores = cross_validate(
            pipe, X_train, y_train, groups=groups_train, cv=gkf, scoring=scoring
        )

        pipe.fit(X_train, y_train)
        trained_pipelines[name] = pipe
        y_pred = pipe.predict(X_test)

        results.append({
            "Model": name,
            "CV_MAE": round(-cv_scores["test_MAE"].mean(), 3),
            "CV_RMSE": round(-cv_scores["test_RMSE"].mean(), 3),
            "CV_R2": round(cv_scores["test_R2"].mean(), 3),
            "Test_MAE": round(mean_absolute_error(y_test, y_pred), 3),
            "Test_RMSE": round(root_mean_squared_error(y_test, y_pred), 3),
            "Test_R2": round(r2_score(y_test, y_pred), 3),
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_DIR / "wyniki_porownanie_modeli.csv", index=False)
    joblib.dump(trained_pipelines, OUTPUT_DIR / "wytrenowane_modele.joblib")

    print("\n=== WYNIKI WALIDACJI KRZYŻOWEJ (GroupKFold) I ZBIORU TESTOWEGO ===")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()