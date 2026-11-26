"""ED408 Statistical Machine Learning II Lab - Stacking on the Bank Marketing data.

Question: implement stacking without the standard stacking estimator.
  1. Train three base models: Logistic Regression, Random Forest and SVM.
  2. Generate out-of-fold predictions using five-fold cross-validation.
  3. Construct a second-level dataset from the out-of-fold predictions.
  4. Train a Logistic Regression meta-learner.
  5. Compare against hard voting, soft voting and individual base models.
  6. Show the performance inflation when the meta-learner is trained on
     in-sample predictions.

Run:  python stacking_lab.py > results/run_output.txt
Plots and tables are saved to results/ and results/eda/.
"""

import io
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.colors import LinearSegmentedColormap
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             log_loss, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

SEED = 42
RESULTS = Path("results")
EDA = RESULTS / "eda"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
BLUE, ORANGE = COLORS[0], COLORS[1]
# Columns where the IQR check finds real extreme values (see the EDA part).
CAP_COLUMNS = ["age", "campaign"]


# ---------------- helper functions ----------------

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


def save(fig, name):
    fig.tight_layout()
    fig.savefig(EDA / name, dpi=150)
    plt.close(fig)


# ================ Part 0: EDA, outlier detection, preprocessing ================
EDA.mkdir(parents=True, exist_ok=True)
df = load_raw()
numeric = df.select_dtypes(include="number").columns.tolist()
categorical = [c for c in df.select_dtypes(exclude="number").columns if c != "y"]

print("Shape:", df.shape)
print("Numeric columns:", numeric)
print("Categorical columns:", categorical)
print("Missing (NaN) values:", int(df.isna().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))

# 1. Target balance
counts = df["y"].value_counts()
print("\nTarget counts:\n", counts.to_string(), sep="")
print(f"Positive rate: {(df['y'] == 'yes').mean():.3f}")
fig, ax = plt.subplots(figsize=(5, 4))
bars = ax.bar(counts.index, counts.values, color=[BLUE, ORANGE], width=0.6)
ax.bar_label(bars, labels=[f"{v:,} ({v / len(df):.1%})" for v in counts.values], padding=3)
ax.set(title="Target: subscribed to a term deposit?", ylabel="Number of clients")
clean_axes(ax)
save(fig, "01_target_balance.png")

# 2. Distributions of the numeric columns
fig, axes = plt.subplots(2, 5, figsize=(16, 6))
for ax, col in zip(axes.flat, numeric):
    ax.hist(df[col], bins=40, color=BLUE)
    ax.set_title(col)
    clean_axes(ax)
fig.suptitle("Distribution of numeric features")
save(fig, "02_numeric_histograms.png")

# 3. "unknown" values (this dataset's version of missing data)
unknown = (df[categorical] == "unknown").sum()
unknown = unknown[unknown > 0].sort_values()
print("\n'unknown' values per column:\n", unknown.to_string(), sep="")
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.barh(unknown.index, unknown.values, color=ORANGE)
ax.bar_label(bars, labels=[f"{v:,} ({v / len(df):.1%})" for v in unknown.values], padding=3)
ax.set(title='"unknown" entries per column', xlabel="Rows")
ax.set_xlim(0, unknown.max() * 1.3)
clean_axes(ax)
save(fig, "03_unknown_values.png")

# 4. Subscription rate for each category
fig, axes = plt.subplots(2, 5, figsize=(18, 8))
for ax, col in zip(axes.flat, categorical):
    rate = df.groupby(col)["y"].apply(lambda s: (s == "yes").mean()).sort_values()
    ax.barh(rate.index, rate.values, color=BLUE)
    ax.axvline((df["y"] == "yes").mean(), color=ORANGE, ls="--", lw=1.5)
    ax.set_title(col)
    ax.tick_params(axis="y", labelsize=8)
    clean_axes(ax)
fig.suptitle("Subscription rate by category (dashed line = overall rate 11.3%)")
save(fig, "04_rate_by_category.png")

# 5. Correlation between numeric columns
corr = df[numeric].corr()
cmap = LinearSegmentedColormap.from_list("blue_orange", [BLUE, "#f2f2f2", ORANGE])
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(numeric)), numeric, rotation=45, ha="right")
ax.set_yticks(range(len(numeric)), numeric)
for i in range(len(numeric)):
    for j in range(len(numeric)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Correlation of numeric features")
save(fig, "05_correlation_heatmap.png")
print("\nStrongest correlations:")
pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
print(pairs.abs().sort_values(ascending=False).head(5).round(3).to_string())

# 6. Why duration is dropped
fig, ax = plt.subplots(figsize=(5, 4))
ax.boxplot([df.loc[df.y == "no", "duration"], df.loc[df.y == "yes", "duration"]],
           tick_labels=["no", "yes"], showfliers=False)
ax.set(title="Call duration by outcome (leaks the target)", xlabel="Subscribed",
       ylabel="Duration (seconds)")
clean_axes(ax)
save(fig, "06_duration_leak.png")
print("\nMedian call duration: no =", df.loc[df.y == "no", "duration"].median(),
      " yes =", df.loc[df.y == "yes", "duration"].median())

# 7. Outlier detection with the IQR rule (1.5 x IQR beyond Q1/Q3)
rows = []
for col in numeric:
    low, high = iqr_bounds(df[col])
    n = int(((df[col] < low) | (df[col] > high)).sum())
    rows.append({"column": col, "q1": df[col].quantile(0.25), "q3": df[col].quantile(0.75),
                 "lower_fence": low, "upper_fence": high, "min": df[col].min(),
                 "max": df[col].max(), "n_outliers": n, "pct_outliers": 100 * n / len(df)})
outliers = pd.DataFrame(rows).set_index("column")
outliers.to_csv(EDA / "outlier_summary.csv", float_format="%.3f")
print("\nIQR outlier check:\n", outliers.round(2).to_string(), sep="")

fig, axes = plt.subplots(2, 5, figsize=(16, 6))
for ax, col in zip(axes.flat, numeric):
    ax.boxplot(df[col], widths=0.5, flierprops={"marker": ".", "markersize": 3,
                                                 "markeredgecolor": ORANGE})
    ax.set_title(f"{col}\n{outliers.loc[col, 'n_outliers']} outliers", fontsize=10)
    ax.set_xticks([])
    clean_axes(ax)
fig.suptitle("Box plots: points beyond the whiskers are IQR outliers")
save(fig, "07_outlier_boxplots.png")

# 8. pdays: the "outliers" are really everyone who was contacted before
print(f"\npdays == 999 (never contacted): {(df.pdays == 999).mean():.1%} of rows")
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
never = (df.pdays == 999).value_counts().rename({True: "999 (never)", False: "0-27 days"})
axes[0].bar(never.index, never.values, color=[BLUE, ORANGE], width=0.6)
axes[0].set(title="pdays: 999 is a code, not a day count", ylabel="Rows")
axes[1].hist(df.loc[df.pdays != 999, "pdays"], bins=27, color=ORANGE)
axes[1].set(title="pdays for clients contacted before", xlabel="Days since last contact")
for ax in axes:
    clean_axes(ax)
save(fig, "08_pdays_code.png")

# 9. Effect of capping age and campaign at their IQR fences
fig, axes = plt.subplots(1, len(CAP_COLUMNS), figsize=(11, 4))
for ax, col in zip(axes, CAP_COLUMNS):
    low, high = iqr_bounds(df[col])
    capped = df[col].clip(low, high)
    ax.boxplot([df[col], capped], tick_labels=["original", "capped"], widths=0.5,
               flierprops={"marker": ".", "markersize": 3, "markeredgecolor": ORANGE})
    ax.set_title(f"{col}: capped at {high:.1f}")
    clean_axes(ax)
fig.suptitle("Outlier treatment: values above the upper fence are clipped to it")
save(fig, "09_capping_before_after.png")

# Cleaning: drop duplicates and duration, turn pdays into a flag (see clean()).
# Capping, scaling and one-hot encoding happen inside each model pipeline.
X, y = clean(df)
print("\nAfter cleaning:", X.shape, f"positive rate {y.mean():.3f}")
print("Columns used:", X.columns.tolist())
print(f"Saved EDA plots and tables to {EDA}/\n")


# ================ Parts 1-6: stacking ================
pd.set_option("display.float_format", "{:.4f}".format)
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
