"""Exploratory analysis, preprocessing checks and outlier detection.

Saves every plot and table to results/eda/. Run: python eda.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from data import CAP_COLUMNS, clean, iqr_bounds, load_raw

OUT = Path("results/eda")
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#00b894", "#bdbdbd"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


OUT.mkdir(parents=True, exist_ok=True)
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
outliers.to_csv(OUT / "outlier_summary.csv", float_format="%.3f")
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

# Cleaning summary (the same steps stacking.py uses)
X, y = clean(df)
print("\nAfter cleaning:", X.shape, f"positive rate {y.mean():.3f}")
print("Columns used:", X.columns.tolist())
print(f"\nSaved plots and tables to {OUT}/")
