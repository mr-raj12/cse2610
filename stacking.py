"""Stacking built by hand on the UCI Bank Marketing data (ED408 SML-II lab).

Runs all six parts of the lab in one go and writes the tables and plots to
results/. Usage:

    python stacking.py                       # uses ./bank+marketing.zip
    python stacking.py --data path/to/bank+marketing.zip
"""

import argparse
import io
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

SEED = 42
N_FOLDS = 5
RESULTS = Path("results")
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def load_bank_data(zip_path):
    """Read bank-additional-full.csv straight out of the nested UCI zip."""
    with zipfile.ZipFile(zip_path) as outer:
        inner_bytes = outer.read("bank-additional.zip")
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
        with inner.open("bank-additional/bank-additional-full.csv") as f:
            df = pd.read_csv(f, sep=";")

    # The dataset notes say `duration` is only known after the call ends, so
    # keeping it would leak the answer. Drop it for a realistic model.
    df = df.drop(columns="duration")
    y = (df.pop("y") == "yes").astype(int).to_numpy()
    return df, y


def make_base_models(X):
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    numeric = X.select_dtypes(include="number").columns.tolist()
    # Preprocessing lives inside every pipeline, so each CV fold fits its own
    # scaler and encoder and nothing from the held-out fold leaks in.
    prep = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    # SVC(probability=True) is deprecated as of scikit-learn 1.9; this does the
    # same Platt scaling explicitly.
    svm = CalibratedClassifierCV(
        SVC(kernel="rbf", C=1.0, gamma="scale", cache_size=1000, random_state=SEED),
        method="sigmoid", cv=3, ensemble=False,
    )
    return {
        "Logistic Regression": make_pipeline(clone(prep), LogisticRegression(max_iter=2000)),
        "Random Forest": make_pipeline(
            clone(prep), RandomForestClassifier(n_estimators=300, random_state=SEED)
        ),
        "SVM (RBF)": make_pipeline(clone(prep), svm),
    }


def _fit_predict(model, X_fit, y_fit, X_out, score_fit_rows):
    fitted = clone(model).fit(X_fit, y_fit)
    out = fitted.predict_proba(X_out)[:, 1]
    fit = fitted.predict_proba(X_fit)[:, 1] if score_fit_rows else None
    return out, fit


def build_level_two(models, X_train, y_train, X_test):
    """Fit every base model once per fold and once on the full training set.

    Returns three level-2 matrices with one column per base model (the
    predicted P(y=1)):
      oof       - each training row scored by a model that never saw it
      in_sample - each training row scored by the full-data model (leaky)
      test      - test rows scored by the full-data model
    """
    folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X_train, y_train))
    jobs = []
    for name, model in models.items():
        for k, (tr, va) in enumerate(folds):
            jobs.append((name, k, model, X_train.iloc[tr], y_train[tr], X_train.iloc[va]))
        jobs.append((name, "full", model, X_train, y_train, X_test))

    outputs = Parallel(n_jobs=-1)(
        delayed(_fit_predict)(m, Xf, yf, Xo, k == "full") for _, k, m, Xf, yf, Xo in jobs
    )

    n_models = len(models)
    oof = np.zeros((len(X_train), n_models))
    in_sample = np.zeros((len(X_train), n_models))
    test = np.zeros((len(X_test), n_models))
    names = list(models)
    for (name, k, *_), (proba, proba_fit) in zip(jobs, outputs):
        j = names.index(name)
        if k == "full":
            test[:, j] = proba
            in_sample[:, j] = proba_fit
        else:
            oof[folds[k][1], j] = proba
    return oof, in_sample, test


def scores(y_true, proba=None, labels=None):
    if labels is None:
        labels = (proba >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_true, labels),
        "f1": f1_score(y_true, labels),
        "roc_auc": roc_auc_score(y_true, proba) if proba is not None else np.nan,
        "pr_auc": average_precision_score(y_true, proba) if proba is not None else np.nan,
    }


def plot_roc(y_test, curves, path):
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot([0, 1], [0, 1], color="#bdbdbd", lw=1, ls="--")
    for (name, proba), color in zip(curves.items(), COLORS):
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        ax.plot(fpr, tpr, lw=2, color=color, label=f"{name} (AUC {auc:.3f})")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC curves on the held-out test set", xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    _tidy(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_inflation(table, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    x = np.arange(len(table))
    w = 0.36
    bars = [
        ax.bar(x - w / 2 - 0.01, table["estimated_roc_auc"], w, color=COLORS[0],
               label="Estimated during training (5-fold CV on level-2 data)"),
        ax.bar(x + w / 2 + 0.01, table["test_roc_auc"], w, color=COLORS[1],
               label="Actual on held-out test set"),
    ]
    for group in bars:
        ax.bar_label(group, fmt="%.3f", padding=3, fontsize=9)
    ax.set_xticks(x, table.index)
    ax.set(ylabel="ROC-AUC (axis starts at 0.5 = chance)", ylim=(0.5, 1.05),
           title="Meta-learner: what it promises vs what it delivers")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=9)
    _tidy(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _tidy(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="bank+marketing.zip")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    pd.set_option("display.float_format", "{:.4f}".format)

    X, y = load_bank_data(args.data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"Rows: {len(X)}  features: {X.shape[1]}  positive rate: {y.mean():.3f}")
    print(f"Train: {len(X_train)}  Test: {len(X_test)}\n")

    # Parts 1-3: base models, out-of-fold predictions, level-2 dataset
    models = make_base_models(X)
    names = list(models)
    oof, in_sample, test = build_level_two(models, X_train, y_train, X_test)
    level_two = pd.DataFrame(oof, columns=names).assign(y=y_train)
    level_two.to_csv(RESULTS / "level2_oof_train.csv", index=False, float_format="%.4f")
    print("Level-2 training set (first rows, out-of-fold P(y=1)):")
    print(level_two.head(), "\n")

    # Part 4: logistic regression meta-learner on the out-of-fold predictions
    meta = LogisticRegression().fit(oof, y_train)
    stack_proba = meta.predict_proba(test)[:, 1]

    # Part 5: compare against voting and the individual base models
    hard_vote = ((test >= 0.5).sum(axis=1) >= 2).astype(int)
    soft_vote = test.mean(axis=1)
    rows = {name: scores(y_test, test[:, j]) for j, name in enumerate(names)}
    rows["Hard voting"] = scores(y_test, labels=hard_vote)
    rows["Soft voting"] = scores(y_test, soft_vote)
    rows["Stacking (OOF meta-learner)"] = scores(y_test, stack_proba)
    comparison = pd.DataFrame(rows).T
    comparison.to_csv(RESULTS / "test_comparison.csv", float_format="%.4f")
    print("Test-set comparison (threshold 0.5 for accuracy and F1):")
    print(comparison, "\n")

    plot_roc(y_test, {
        **{name: test[:, j] for j, name in enumerate(names)},
        "Soft voting": soft_vote,
        "Stacking (OOF)": stack_proba,
    }, RESULTS / "roc_curves.png")

    # Part 6: the same meta-learner trained on in-sample predictions instead
    leaky_meta = LogisticRegression().fit(in_sample, y_train)
    leaky_proba = leaky_meta.predict_proba(test)[:, 1]

    base_auc = pd.DataFrame({
        "in_sample_train_auc": [roc_auc_score(y_train, in_sample[:, j]) for j in range(len(names))],
        "oof_train_auc": [roc_auc_score(y_train, oof[:, j]) for j in range(len(names))],
        "test_auc": [roc_auc_score(y_test, test[:, j]) for j in range(len(names))],
    }, index=names)
    base_auc.to_csv(RESULTS / "base_model_auc_by_source.csv", float_format="%.4f")
    print("Base-model AUC by where the predictions came from:")
    print(base_auc, "\n")

    cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    inflation = {}
    for label, Z, model, proba in [
        ("Out-of-fold (correct)", oof, meta, stack_proba),
        ("In-sample (leaky)", in_sample, leaky_meta, leaky_proba),
    ]:
        est = cross_val_predict(LogisticRegression(), Z, y_train, cv=cv, method="predict_proba")[:, 1]
        test_scores = scores(y_test, proba)
        inflation[label] = {
            "estimated_roc_auc": roc_auc_score(y_train, est),
            "test_roc_auc": test_scores["roc_auc"],
            "estimated_f1": f1_score(y_train, est >= 0.5),
            "test_f1": test_scores["f1"],
            "test_log_loss": log_loss(y_test, proba),
            "test_predicted_positives": int((proba >= 0.5).sum()),
            **{f"coef_{n}": c for n, c in zip(names, model.coef_[0])},
        }
    inflation = pd.DataFrame(inflation).T
    inflation["auc_gap"] = inflation["estimated_roc_auc"] - inflation["test_roc_auc"]
    inflation.to_csv(RESULTS / "inflation.csv", float_format="%.4f")
    print("Performance inflation from in-sample level-2 data:")
    print(inflation.T, "\n")

    plot_inflation(inflation, RESULTS / "inflation.png")
    print(f"Wrote tables and plots to {RESULTS}/")


if __name__ == "__main__":
    main()
