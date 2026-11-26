"""Loading and cleaning the Bank Marketing data. Used by eda.py and stacking.py."""

import io
import zipfile

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Columns where the IQR check finds real extreme values (see eda.py).
CAP_COLUMNS = ["age", "campaign"]


def load_raw(zip_path="bank+marketing.zip"):
    # The UCI download is a zip inside a zip.
    with zipfile.ZipFile(zip_path) as outer:
        inner = zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip")))
    with inner.open("bank-additional/bank-additional-full.csv") as f:
        return pd.read_csv(f, sep=";")


def clean(df):
    df = df.drop_duplicates().copy()

    # duration is only known after the call ends, so it leaks the target.
    df = df.drop(columns="duration")

    # pdays = 999 means "never contacted before". It is a code, not a number of
    # days, so replace the column with a yes/no flag.
    df["contacted_before"] = (df["pdays"] != 999).astype(int)
    df = df.drop(columns="pdays")

    # "unknown" is left as its own category: it is informative (e.g. default).
    y = (df.pop("y") == "yes").astype(int).to_numpy()
    return df, y


def iqr_bounds(values):
    q1, q3 = np.percentile(values, [25, 75], axis=0)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


class IQRCapper(BaseEstimator, TransformerMixin):
    """Clip each column to the IQR fences learned in fit()."""

    def fit(self, X, y=None):
        self.low_, self.high_ = iqr_bounds(np.asarray(X, dtype=float))
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)


def make_preprocessor(X):
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    numeric = [c for c in X.select_dtypes(include="number").columns if c not in CAP_COLUMNS]
    # This goes inside every model pipeline, so the fences, scaler and encoder
    # are fitted on the training folds only.
    return ColumnTransformer([
        ("capped", make_pipeline(IQRCapper(), StandardScaler()), CAP_COLUMNS),
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
