import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_COLS,
    COLLINEAR_COLS,
    DATA_PATH,
    GROUP_COL,
    RANDOM_STATE,
    TARGET_COL,
)


def load_raw_data(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    # Usunięcie końcowej spacji w nazwie kolumny 'Work load Average/day '
    df.columns = df.columns.str.strip()
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    # Usunięcie 3 niekompletnych wierszy końcowych z Month of absence == 0
    cleaned = df[df["Month of absence"] != 0].copy()
    # Usunięcie wagi i wzrostu ze względu na deterministyczną zależność z BMI
    cleaned = cleaned.drop(columns=COLLINEAR_COLS)
    return cleaned


def split_group_data(df: pd.DataFrame, test_size: float = 0.2):
    X = df.drop(columns=[TARGET_COL, GROUP_COL])
    y = df[TARGET_COL]
    groups = df[GROUP_COL]

    # Podział grupowy po ID pracownika zapobiega wyciekowi obserwacji tej samej osoby
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
    groups_train = groups.iloc[train_idx].copy()
    groups_test = groups.iloc[test_idx].copy()

    assert set(groups_train).isdisjoint(set(groups_test)), "Wykryto wspólne ID w train i test!"
    return X_train, X_test, y_train, y_test, groups_train, groups_test


def build_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    numeric_cols = [col for col in feature_columns if col not in CATEGORICAL_COLS]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, CATEGORICAL_COLS),
    ])
