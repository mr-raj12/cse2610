"""Stacking by hand on the Bank Marketing data (ED408 SML-II lab).

Covers all six parts of the lab and saves tables and plots to results/.
Run eda.py first if you want the data exploration plots.

    python stacking.py
    python stacking.py --data path/to/bank+marketing.zip
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             log_loss, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

from data import clean, load_raw, make_preprocessor

SEED = 42
RESULTS = Path("results")
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def fit_and_predict(model, X_fit, y_fit, X_pred, also_predict_fit_rows=False):
    model = clone(model).fit(X_fit, y_fit)
    pred = model.predict_proba(X_pred)[:, 1]
    fit_pred = model.predict_proba(X_fit)[:, 1] if also_predict_fit_rows else None
    return pred, fit_pred


def evaluate(y_true, proba=None, labels=None):
    if labels is None:
        labels = (proba >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_true, labels),
        "f1": f1_score(y_true, labels),
        "roc_auc": roc_auc_score(y_true, proba) if proba is not None else np.nan,
        "pr_auc": average_precision_score(y_true, proba) if proba is not None else np.nan,
    }


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


parser = argparse.ArgumentParser()
parser.add_argument("--data", default="bank+marketing.zip")
args = parser.parse_args()
RESULTS.mkdir(exist_ok=True)
pd.set_option("display.float_format", "{:.4f}".format)

X, y = clean(load_raw(args.data))
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"Rows after cleaning: {len(X)}  features: {X.shape[1]}  positive rate: {y.mean():.3f}")
print(f"Train: {len(X_train)}  Test: {len(X_test)}\n")

# ---- Part 1: the three base models ----
# SVC(probability=True) is deprecated in scikit-learn 1.9, so the Platt scaling
# is done with CalibratedClassifierCV instead.
svm = CalibratedClassifierCV(SVC(kernel="rbf", cache_size=1000, random_state=SEED),
                             method="sigmoid", cv=3, ensemble=False)
models = {
    "Logistic Regression": make_pipeline(make_preprocessor(X), LogisticRegression(max_iter=2000)),
    "Random Forest": make_pipeline(make_preprocessor(X),
                                   RandomForestClassifier(n_estimators=300, random_state=SEED)),
    "SVM (RBF)": make_pipeline(make_preprocessor(X), svm),
}
names = list(models)

# ---- Part 2: out-of-fold predictions with 5-fold CV ----
# Every base model is trained 5 times (once per fold) plus once on the whole
# training set. All 18 fits are independent, so they run in parallel.
folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_train, y_train))
jobs = []
for name in names:
    for train_idx, val_idx in folds:
        jobs.append(delayed(fit_and_predict)(models[name], X_train.iloc[train_idx],
                                             y_train[train_idx], X_train.iloc[val_idx]))
    jobs.append(delayed(fit_and_predict)(models[name], X_train, y_train, X_test, True))
results = Parallel(n_jobs=-1)(jobs)

oof = np.zeros((len(X_train), 3))        # each row predicted by a model that never saw it
in_sample = np.zeros((len(X_train), 3))  # each row predicted by a model trained on it (leaky)
test = np.zeros((len(X_test), 3))        # test rows, from the full-data models
for j in range(3):
    model_results = results[j * 6:(j + 1) * 6]
    for (train_idx, val_idx), (pred, _) in zip(folds, model_results[:5]):
        oof[val_idx, j] = pred
    test[:, j], in_sample[:, j] = model_results[5]

# ---- Part 3: the level-2 dataset ----
level_two = pd.DataFrame(oof, columns=names)
level_two["y"] = y_train
level_two.to_csv(RESULTS / "level2_oof_train.csv", index=False, float_format="%.4f")
print("Level-2 training set (out-of-fold P(y=1), first rows):")
print(level_two.head(), "\n")

# ---- Part 4: logistic regression meta-learner ----
meta = LogisticRegression().fit(oof, y_train)
stack_proba = meta.predict_proba(test)[:, 1]
print("Meta-learner weights:", {n: round(float(c), 3) for n, c in zip(names, meta.coef_[0])}, "\n")

# ---- Part 5: compare with voting and the single models ----
hard_vote = ((test >= 0.5).sum(axis=1) >= 2).astype(int)  # majority of 3 labels
soft_vote = test.mean(axis=1)                              # average probability

table = {}
for j, name in enumerate(names):
    table[name] = evaluate(y_test, test[:, j])
table["Hard voting"] = evaluate(y_test, labels=hard_vote)
table["Soft voting"] = evaluate(y_test, soft_vote)
table["Stacking (OOF meta-learner)"] = evaluate(y_test, stack_proba)
comparison = pd.DataFrame(table).T
comparison.to_csv(RESULTS / "test_comparison.csv", float_format="%.4f")
print("Test-set comparison (threshold 0.5 for accuracy and F1):")
print(comparison, "\n")

curves = {name: test[:, j] for j, name in enumerate(names)}
curves["Soft voting"] = soft_vote
curves["Stacking (OOF)"] = stack_proba
fig, ax = plt.subplots(figsize=(6.4, 5.6))
ax.plot([0, 1], [0, 1], color="#bdbdbd", lw=1, ls="--")
for (name, proba), color in zip(curves.items(), COLORS):
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax.plot(fpr, tpr, lw=2, color=color,
            label=f"{name} (AUC {roc_auc_score(y_test, proba):.3f})")
ax.set(xlabel="False positive rate", ylabel="True positive rate",
       title="ROC curves on the held-out test set", xlim=(0, 1), ylim=(0, 1.01))
ax.legend(loc="lower right", frameon=False, fontsize=9)
clean_axes(ax)
fig.tight_layout()
fig.savefig(RESULTS / "roc_curves.png", dpi=150)
plt.close(fig)

# ---- Part 6: meta-learner trained on in-sample predictions ----
leaky_meta = LogisticRegression().fit(in_sample, y_train)
leaky_proba = leaky_meta.predict_proba(test)[:, 1]

base_auc = pd.DataFrame({
    "in_sample_train_auc": [roc_auc_score(y_train, in_sample[:, j]) for j in range(3)],
    "oof_train_auc": [roc_auc_score(y_train, oof[:, j]) for j in range(3)],
    "test_auc": [roc_auc_score(y_test, test[:, j]) for j in range(3)],
}, index=names)
base_auc.to_csv(RESULTS / "base_model_auc_by_source.csv", float_format="%.4f")
print("Base-model AUC by where the predictions came from:")
print(base_auc, "\n")

# "Estimated" = what 5-fold CV on the level-2 training data would report.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
inflation = {}
for label, Z, model, proba in [("Out-of-fold (correct)", oof, meta, stack_proba),
                               ("In-sample (leaky)", in_sample, leaky_meta, leaky_proba)]:
    est = cross_val_predict(LogisticRegression(), Z, y_train, cv=cv, method="predict_proba")[:, 1]
    row = {
        "estimated_roc_auc": roc_auc_score(y_train, est),
        "test_roc_auc": roc_auc_score(y_test, proba),
        "estimated_f1": f1_score(y_train, est >= 0.5),
        "test_f1": f1_score(y_test, proba >= 0.5),
        "test_log_loss": log_loss(y_test, proba),
        "test_predicted_positives": int((proba >= 0.5).sum()),
    }
    for name, coef in zip(names, model.coef_[0]):
        row[f"coef_{name}"] = coef
    inflation[label] = row
inflation = pd.DataFrame(inflation).T
inflation["auc_gap"] = inflation["estimated_roc_auc"] - inflation["test_roc_auc"]
inflation.to_csv(RESULTS / "inflation.csv", float_format="%.4f")
print("Performance inflation from in-sample level-2 data:")
print(inflation.T, "\n")

fig, ax = plt.subplots(figsize=(6.4, 4.4))
x = np.arange(len(inflation))
est_bars = ax.bar(x - 0.19, inflation["estimated_roc_auc"], 0.36, color=COLORS[0],
                  label="Estimated during training (5-fold CV on level-2 data)")
test_bars = ax.bar(x + 0.19, inflation["test_roc_auc"], 0.36, color=COLORS[1],
                   label="Actual on held-out test set")
ax.bar_label(est_bars, fmt="%.3f", padding=3, fontsize=9)
ax.bar_label(test_bars, fmt="%.3f", padding=3, fontsize=9)
ax.set_xticks(x, inflation.index)
ax.set(ylabel="ROC-AUC (axis starts at 0.5 = chance)", ylim=(0.5, 1.05),
       title="Meta-learner: what it promises vs what it delivers")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=9)
clean_axes(ax)
fig.tight_layout()
fig.savefig(RESULTS / "inflation.png", dpi=150)
plt.close(fig)

print(f"Saved tables and plots to {RESULTS}/")
