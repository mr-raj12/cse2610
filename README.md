# Stacking from scratch on the Bank Marketing data

ED408 Statistical Machine Learning II lab. The task (see `problems.txt`) is to
build a stacked ensemble by hand, without scikit-learn's `StackingClassifier`,
compare it with voting and with the individual models, and show what goes wrong
when the meta-learner is trained on in-sample predictions.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python stacking.py
```

The script reads the CSV directly from `bank+marketing.zip`, the archive as
downloaded from UCI, so there is nothing to extract. A full run takes about four
minutes on a 16-core machine, and most of that time goes to the SVM. Every
random step is seeded, so the numbers below come out the same on every run.

## Data

I used `bank-additional-full.csv`: 41,188 phone-call records with 20 inputs and
a yes/no target (did the client subscribe to a term deposit). Only 11.3% of the
records are positive, so a model that always says "no" already gets 88.7%
accuracy. That is why I rely on ROC-AUC and PR-AUC more than accuracy below.

I dropped `duration` (the length of the call). The dataset notes point out that
it isn't known until the call is over, by which point the outcome is known too,
so keeping it would leak the answer. The remaining 19 features go through a
`StandardScaler` (numeric) and a `OneHotEncoder` (categorical). Both sit inside
each model's pipeline, so every CV fold fits its own preprocessing.

The data is split 80/20 with stratification: 32,950 rows for training and 8,238
for the test set. The test set is not used until the final evaluation.

## Method

1. **Base models.** Logistic Regression, a Random Forest (300 trees) and an RBF
   SVM. `SVC(probability=True)` is deprecated in scikit-learn 1.9, so the SVM is
   wrapped in `CalibratedClassifierCV(method="sigmoid")`, which does the same
   Platt scaling explicitly.
2. **Out-of-fold predictions.** The training set is cut into 5 stratified folds.
   For each fold, a fresh copy of every base model is trained on the other four
   folds and predicts P(yes) for the held-out fold. After five rounds, every
   training row has a prediction from a model that never saw it.
3. **Level-2 dataset.** These predictions form a 32,950 × 3 matrix (one column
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
(0.8052) and the same meta-learner coefficients to four decimal places.

## Results

### Test-set comparison

| Model | Accuracy | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.9009 | 0.3322 | 0.8008 | 0.4648 |
| Random Forest | 0.8963 | 0.3969 | 0.7876 | 0.4340 |
| SVM (RBF) | 0.9028 | 0.3493 | 0.7060 | 0.4214 |
| Hard voting | 0.9029 | 0.3528 | n/a | n/a |
| Soft voting | 0.9028 | 0.3472 | 0.8036 | 0.4768 |
| **Stacking (OOF)** | 0.9013 | 0.3663 | **0.8052** | 0.4729 |

Accuracy and F1 use a 0.5 threshold. Hard voting outputs only labels, so it has
no ranking score and no AUC.

![ROC curves](results/roc_curves.png)

The stack has the best ROC-AUC, and its PR-AUC is about the same as soft
voting's. The gains over the best single model (Logistic Regression) are small,
roughly +0.004 AUC and +0.008 PR-AUC. That fits this dataset: the three base
models make largely the same mistakes, and an ensemble can only improve where
its members disagree.

The meta-learner's weights show how it uses the base models: 4.69 for Logistic
Regression, 2.34 for the Random Forest and -0.95 for the SVM. It relies mostly
on the best-calibrated model and uses the forest as a correction. The SVM's
probabilities are highly correlated with the other two and carry little new
information, so it gets a small negative weight. Soft voting has no way to do
this and gives each model a third.

At a 0.5 threshold, accuracy barely changes between models (0.896 to 0.903)
and F1 depends mostly on how many positives each model predicts. Neither
separates the models well on this imbalanced data. If one threshold had to be
chosen for deployment, it should be tuned on the out-of-fold predictions, not
left at 0.5.

### Performance inflation from in-sample predictions

The base models' training-set AUC depends heavily on whether the predictions
are in-sample or out-of-fold:

| Base model | In-sample train AUC | Out-of-fold train AUC | Test AUC |
|---|---|---|---|
| Logistic Regression | 0.7932 | 0.7887 | 0.8008 |
| Random Forest | **0.9999** | 0.7715 | 0.7876 |
| SVM (RBF) | 0.8922 | 0.6965 | 0.7060 |

A fully grown Random Forest has essentially memorised its training rows. On
in-sample data its predictions look perfect, so a meta-learner trained on them
puts nearly all its weight on the forest (coefficient 17.69, versus 2.34 for
the correct stack) and turns negative on Logistic Regression, which is actually
the most reliable model on new data.

| Meta-learner trained on | AUC estimated during training | Test AUC | Gap | Test log-loss |
|---|---|---|---|---|
| Out-of-fold predictions | 0.7902 | **0.8052** | -0.015 | **0.2717** |
| In-sample predictions | 0.9999 | 0.7816 | **+0.218** | 0.4743 |

The "estimated" column is a 5-fold cross-validation of the meta-learner on its
own level-2 training data, which is the figure you would report if you had no
separate test set.

![Inflation](results/inflation.png)

The leaky stack estimates its own AUC at 0.9999 but scores 0.78 on the test
set. That is 0.22 of inflation, and it ends up worse than both the correct stack
and plain Logistic Regression. The correct stack's estimate (0.790) is a fair
guide to its test score (0.805).

The leaky stack's probabilities are also overconfident: its test log-loss
(0.474) is almost double that of the correct stack (0.272). Its test F1 at 0.5
happens to be higher (0.407 vs 0.366), but only because the overconfidence
pushes more predictions over the threshold (547 positives vs 355, out of 928
real positives). It is a side effect of the threshold, not a better model, and
the AUC and log-loss both rank it lower.

## Files

| Path | Contents |
|---|---|
| `stacking.py` | The full experiment: data loading, OOF stacking, voting, leakage demo, plots |
| `bank+marketing.zip` | Dataset as downloaded from UCI |
| `results/run_output.txt` | Console output of the run reported above |
| `results/test_comparison.csv` | Test-set metrics for all six models |
| `results/level2_oof_train.csv` | The level-2 training set (OOF predictions + label) |
| `results/base_model_auc_by_source.csv` | In-sample vs OOF vs test AUC per base model |
| `results/inflation.csv` | Correct vs leaky meta-learner: estimates, test scores, coefficients |
| `results/roc_curves.png`, `results/inflation.png` | Figures shown above |
| `deliverables.zip` | Everything above in one archive |
