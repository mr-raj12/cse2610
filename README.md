# Stacking from scratch on the Bank Marketing data

ED408 Statistical Machine Learning II lab. The task (see `problems.txt`) is to
build a stacked ensemble by hand, without scikit-learn's `StackingClassifier`,
compare it with voting and with the individual models, and show what goes wrong
when the meta-learner is trained on in-sample predictions.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python eda.py        # data exploration, outlier detection -> results/eda/
python stacking.py   # the six lab parts -> results/
```

Both scripts read the CSV directly from `bank+marketing.zip`, the archive as
downloaded from UCI, so there is nothing to extract. `eda.py` takes a few
seconds. `stacking.py` takes about three and a half minutes on a 16-core
machine, mostly for the SVM. Every random step is seeded, so the numbers below
come out the same on every run.

## Data and preprocessing

I used `bank-additional-full.csv`: 41,188 phone-call records with 20 inputs and
a yes/no target (did the client subscribe to a term deposit). All the plots for
this section are in `results/eda/`, and the printed checks are in
`results/eda/eda_output.txt`.

**Target.** Only 11.3% of clients said yes, so a model that always says "no"
already gets 88.7% accuracy. That is why I rely on ROC-AUC and PR-AUC more than
accuracy later on.

![Target balance](results/eda/01_target_balance.png)

**Missing values and duplicates.** There are no NaNs, but six categorical
columns use the value `unknown` instead. The biggest is `default`, where 20.9%
of rows are unknown. I kept `unknown` as a category of its own instead of
dropping or imputing it, because it carries signal: clients with an unknown
default status subscribe at less than half the rate of those with "no". The
data also has 12 exact duplicate rows, which I removed.

![Unknown values](results/eda/03_unknown_values.png)

**Feature distributions and relationships.** The histograms show that the five
economic indicators take only a handful of distinct values (they are monthly
figures shared by everyone called that month). The heatmap shows that three of
them move together: `emp.var.rate`, `euribor3m` and `nr.employed` have
correlations between 0.91 and 0.97. I kept all of them; Logistic Regression
copes with this because of its default L2 penalty, and the forest doesn't care.
Subscription rates differ a lot by category: students and retirees subscribe
far more than blue-collar workers, March, September, October and December are
much better months than May, and clients whose previous campaign succeeded say
yes about 65% of the time.

![Histograms](results/eda/02_numeric_histograms.png)
![Correlation](results/eda/05_correlation_heatmap.png)
![Rate by category](results/eda/04_rate_by_category.png)

**Dropped column.** `duration` is the length of the call. The dataset notes
point out that it isn't known until the call is over, by which point the outcome
is known too. The median call is 164 seconds for "no" and 449 for "yes", so
keeping it would hand the models the answer. I dropped it.

![Duration leak](results/eda/06_duration_leak.png)

**Outlier detection.** I checked every numeric column with the IQR rule (a value
is an outlier if it lies more than 1.5 × IQR below Q1 or above Q3). The counts
are in `results/eda/outlier_summary.csv`:

| Column | Outliers | % of rows | What they are | Action |
|---|---|---|---|---|
| age | 469 | 1.1% | clients aged 70 to 98 | cap at the upper fence |
| campaign | 2,406 | 5.8% | 7 to 56 calls in this campaign | cap at the upper fence |
| pdays | 1,515 | 3.7% | everyone who *was* contacted before | replace column with a flag |
| previous | 5,625 | 13.7% | every non-zero value | keep (Q1 = Q3 = 0, so the rule doesn't apply) |
| cons.conf.idx | 447 | 1.1% | one month's index value, -26.9 | keep (a real value, just past the fence) |
| duration | 2,963 | 7.2% | long calls | column dropped anyway |
| other four | 0 | 0% | | none |

![Box plots](results/eda/07_outlier_boxplots.png)

Not every flagged value is an error. `pdays` is the clearest case: 96.3% of rows
hold 999, which is a code for "never contacted" and not a number of days. The
IQR rule therefore flags the 3.7% of real day counts as outliers. I replaced
`pdays` with a yes/no column `contacted_before`.

![pdays](results/eda/08_pdays_code.png)

The extreme values in `age` and `campaign` are genuine but long-tailed, and they
would pull the scaling for Logistic Regression and the SVM. I capped them at the
upper IQR fence (69.5 years and 6 calls on the full data). The capping is done
by a small `IQRCapper` transformer inside each model's pipeline, so the fences
are learned from the training folds only and nothing leaks from the test set.

![Capping](results/eda/09_capping_before_after.png)

**Encoding and scaling.** After cleaning there are 41,176 rows and 19 features.
Numeric columns go through a `StandardScaler`, and categorical columns through a
`OneHotEncoder`. Like the capping, both are part of each model's pipeline (see
`make_preprocessor` in `data.py`), so every CV fold fits its own preprocessing.

The data is split 80/20 with stratification: 32,940 rows for training and 8,236
for the test set (928 of them positive). The test set is not used until the
final evaluation.

## Method

1. **Base models.** Logistic Regression, a Random Forest (300 trees) and an RBF
   SVM. `SVC(probability=True)` is deprecated in scikit-learn 1.9, so the SVM is
   wrapped in `CalibratedClassifierCV(method="sigmoid")`, which does the same
   Platt scaling explicitly.
2. **Out-of-fold predictions.** The training set is cut into 5 stratified folds.
   For each fold, a fresh copy of every base model is trained on the other four
   folds and predicts P(yes) for the held-out fold. After five rounds, every
   training row has a prediction from a model that never saw it.
3. **Level-2 dataset.** These predictions form a 32,940 × 3 matrix (one column
   per base model) with the original labels. It is saved as
   `results/level2_oof_train.csv`.
4. **Meta-learner.** A Logistic Regression is trained on the level-2 data. For
   the test set, each base model is refit on the full training set, its test
   predictions become the level-2 test features, and the meta-learner scores
   them.
5. **Comparison.** Hard voting is a majority vote of the three base models'
   labels at threshold 0.5. Soft voting averages their probabilities. Both use
   the same full-data base models as the stack.
6. **Leakage demo.** I trained the same meta-learner on in-sample predictions,
   meaning each full-data base model predicts the same rows it was trained on.

To check the hand-written stack, I ran scikit-learn's `StackingClassifier` with
the same base models and folds as a side test. It produced the same test AUC
(0.8008) and the same meta-learner coefficients to four decimal places.

## Results

### Test-set comparison

| Model | Accuracy | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.8985 | 0.3192 | 0.8000 | 0.4538 |
| Random Forest | 0.8936 | 0.3761 | 0.7785 | 0.4264 |
| SVM (RBF) | 0.9010 | 0.3454 | 0.6975 | 0.4050 |
| Hard voting | 0.9008 | 0.3427 | n/a | n/a |
| Soft voting | 0.9002 | 0.3392 | 0.7975 | **0.4657** |
| **Stacking (OOF)** | 0.8992 | 0.3465 | **0.8008** | 0.4635 |

Accuracy and F1 use a 0.5 threshold. Hard voting outputs only labels, so it has
no ranking score and no AUC.

![ROC curves](results/roc_curves.png)

The stack has the best ROC-AUC, and soft voting has a slightly better PR-AUC.
Neither beats the best single model by much: the stack is +0.001 AUC over
Logistic Regression, and +0.010 PR-AUC. That fits this dataset: the three base
models make largely the same mistakes, and an ensemble can only improve where
its members disagree.

The stack's real advantage over soft voting shows in how it treats the weak SVM.
Soft voting gives every model a third, so the SVM pulls its AUC (0.7975) below
plain Logistic Regression. The meta-learner instead weights the models 4.64 for
Logistic Regression, 2.43 for the Random Forest and -1.00 for the SVM. It leans
on the best-calibrated model, uses the forest as a correction, and gives the
SVM a small negative weight because its probabilities are highly correlated with
the other two and add little new information.

At a 0.5 threshold, accuracy barely changes between models (0.894 to 0.901)
and F1 depends mostly on how many positives each model predicts. Neither
separates the models well on this imbalanced data. If one threshold had to be
chosen for deployment, it should be tuned on the out-of-fold predictions, not
left at 0.5.

### Performance inflation from in-sample predictions

The base models' training-set AUC depends heavily on whether the predictions
are in-sample or out-of-fold:

| Base model | In-sample train AUC | Out-of-fold train AUC | Test AUC |
|---|---|---|---|
| Logistic Regression | 0.7925 | 0.7888 | 0.8000 |
| Random Forest | **0.9998** | 0.7765 | 0.7785 |
| SVM (RBF) | 0.8975 | 0.7007 | 0.6975 |

A fully grown Random Forest has essentially memorised its training rows. On
in-sample data its predictions look perfect, so a meta-learner trained on them
puts nearly all its weight on the forest (coefficient 17.61, versus 2.43 for
the correct stack) and turns negative on Logistic Regression (-1.53), which is
actually the most reliable model on new data.

| Meta-learner trained on | AUC estimated during training | Test AUC | Gap | Test log-loss |
|---|---|---|---|---|
| Out-of-fold predictions | 0.7926 | **0.8008** | -0.008 | **0.2747** |
| In-sample predictions | 0.9998 | 0.7729 | **+0.227** | 0.4846 |

The "estimated" column is a 5-fold cross-validation of the meta-learner on its
own level-2 training data, which is the figure you would report if you had no
separate test set.

![Inflation](results/inflation.png)

The leaky stack estimates its own AUC at 0.9998 but scores 0.773 on the test
set. That is 0.23 of inflation, and it ends up worse than the correct stack,
soft voting and plain Logistic Regression. The correct stack's estimate (0.793)
is a fair guide to its test score (0.801).

The leaky stack's probabilities are also overconfident: its test log-loss
(0.485) is 76% higher than the correct stack's (0.275). Its test F1 at 0.5
happens to be higher (0.389 vs 0.347), but only because the overconfidence
pushes more predictions over the threshold (548 positives vs 342, out of 928
real positives). It is a side effect of the threshold, not a better model, and
the AUC and log-loss both rank it lower.

## Files

| Path | Contents |
|---|---|
| `data.py` | Loading, cleaning, IQR capping and the preprocessing pipeline |
| `eda.py` | Data exploration, missing values, correlations, outlier detection |
| `stacking.py` | The six lab parts: OOF stacking, voting, leakage demo, plots |
| `bank+marketing.zip` | Dataset as downloaded from UCI |
| `results/eda/` | Nine EDA plots, `outlier_summary.csv` and `eda_output.txt` |
| `results/run_output.txt` | Console output of the stacking run reported above |
| `results/test_comparison.csv` | Test-set metrics for all six models |
| `results/level2_oof_train.csv` | The level-2 training set (OOF predictions + label) |
| `results/base_model_auc_by_source.csv` | In-sample vs OOF vs test AUC per base model |
| `results/inflation.csv` | Correct vs leaky meta-learner: estimates, test scores, coefficients |
| `results/roc_curves.png`, `results/inflation.png` | Stacking figures shown above |
| `deliverables.zip` | Everything above in one archive |
