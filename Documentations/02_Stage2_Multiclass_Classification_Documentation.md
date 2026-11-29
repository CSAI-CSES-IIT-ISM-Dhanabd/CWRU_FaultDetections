# Stage 2 — Multiclass Fault-Type Classification

## What this stage is for

Stage 2 starts after a sample is known to be faulty. Its job is to
identify which of the three fault types is present:

- Ball
- Inner Race
- Outer Race

It is trained independently from Stage 1. The notebook does not use
Stage 1 predictions or a Stage 1 model. Only rows labelled `Faulty` are
retained, and `FaultType` is the target.

This document describes `stage2-withtunning.ipynb` and the results in
`tuned_stage2_outputs.zip`.

## Data used

The notebook checks the faulty portions of `cwru_train_1.csv` and
`cwru_train_2.csv`. In this run, the faulty subsets match on the
recording identity, fault label and signal features, so the common
subset is used once. The files are not stacked.

| Fault type | Training windows | Original training recordings |
|------------|-----------------:|-----------------------------:|
| Ball       |              228 |                           12 |
| Inner Race |              190 |                           10 |
| Outer Race |              494 |                           26 |
| **Total**  |          **912** |                       **48** |

There are 912 windows, but only 48 independent source recordings.
Windows from the same source file can be related, so the original `File`
value is used as the validation group.

## Models and feature sets compared

Nine model families were compared:

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees
- RBF Support Vector Machine
- K-Nearest Neighbours
- Histogram-based Gradient Boosting
- XGBoost
- Neural Network (MLP)

Two feature sets were evaluated:

- `all_17_signal_features`: all 17 vibration signal features.
- `compact_15_without_stddev_variance`: the 15-feature set after
  removing `StdDev` and `Variance`.

The removal of `StdDev` and `Variance` is an empirical feature-set
comparison for this dataset. It should not be described as proof that
these measurements are universally unhelpful.

The notebook sampled five hyperparameter configurations for each
model-family and feature-set search. The search is randomized and
budgeted, not exhaustive. Class imbalance was addressed with balanced
sample weights for the applicable boosting models; oversampling for KNN
and MLP was restricted to the current training fold.

## Validation and selection

The notebook used nested, recording-aware cross-validation:

- Outer validation: 5 grouped folds.
- Inner hyperparameter search: 3 grouped folds inside each outer
  training partition.
- Group identifier: `File`.
- Primary selection metric: recording-level Macro F1.
- Secondary metric: recording-level balanced accuracy.
- Fold-to-fold variation was also considered.

The saved `outer_group_fold_audit.csv` shows zero recording overlap in
all five folds. Every validation fold contains Ball, Inner Race and
Outer Race recordings. Each fold contains 9 or 10 validation recordings.

For each fold, the inner search selects parameters using only the outer
training recordings. The chosen candidate is refitted on that outer
training partition and then evaluated on the held-out recordings. Once
the model family and feature set are selected, the chosen family is
searched again using all 48 faulty recordings and the final estimator is
fitted on the full faulty training set.

## Model-family comparison

The table below reports the best feature-set configuration for each
family, ranked by mean outer-fold recording-level Macro F1.

| Model family         | Best feature set | Mean outer Macro F1 | Fold SD | Mean outer balanced accuracy |
|----------------------|------------------|--------------------:|--------:|-----------------------------:|
| HistGradientBoosting | Compact 15       |          **0.8681** |  0.0430 |                       0.8678 |
| K-Nearest Neighbours | Compact 15       |              0.8677 |  0.0875 |                   **0.8789** |
| Neural Network (MLP) | All 17           |              0.8195 |  0.1217 |                       0.8311 |
| XGBoost              | Compact 15       |              0.8157 |  0.0969 |                       0.8122 |
| Extra Trees          | Compact 15       |              0.7984 |  0.1029 |                       0.8178 |
| Random Forest        | All 17           |              0.7925 |  0.1607 |                       0.8122 |
| Logistic Regression  | Compact 15       |              0.7666 |  0.1417 |                       0.7844 |
| Decision Tree        | Compact 15       |              0.7526 |  0.0359 |                       0.7967 |
| RBF SVM              | Compact 15       |              0.7482 |  0.1427 |                       0.7656 |

HistGradientBoosting ranked first by mean outer recording-level Macro F1
and had a relatively small fold standard deviation in this run. KNN had
a slightly higher mean balanced accuracy, but its fold-to-fold Macro F1
variation was larger. The notebook selected HistGradientBoosting using
the stated ranking rule.

## Selected model and final settings

The selected model is **HistGradientBoosting** with the
`compact_15_without_stddev_variance` feature set.

The final search over all faulty training recordings selected:

- `learning_rate`: `0.08`
- `max_iter`: `240`
- `max_leaf_nodes`: `7`
- `min_samples_leaf`: `30`
- `l2_regularization`: approximately `0.0001153`

The model bundle is fitted on all 48 faulty training recordings. The
final full-data search score is used to choose the final parameters; it
is not the unbiased performance estimate. The outer grouped validation
results are the main comparison evidence.

## Out-of-fold results

The saved selected-model outer out-of-fold recording predictions cover
all 48 faulty training recordings.

| Metric                                      |     Result |
|---------------------------------------------|-----------:|
| Recording-level pooled accuracy             |     87.50% |
| Recording-level pooled balanced accuracy    |     86.71% |
| Recording-level pooled Macro F1             | **0.8686** |
| Mean outer-fold recording Macro F1          | **0.8681** |
| Standard deviation across outer folds       |     0.0430 |
| Mean outer-fold recording balanced accuracy |     0.8678 |

The pooled out-of-fold confusion matrix, with rows as actual classes and
columns as predicted classes in the order Ball, Inner Race, Outer Race,
is:

| Actual / predicted | Ball | Inner Race | Outer Race |
|--------------------|-----:|-----------:|-----------:|
| Ball               |   11 |          0 |          1 |
| Inner Race         |    1 |          8 |          1 |
| Outer Race         |    3 |          0 |         23 |

The class-wise pooled out-of-fold F1 scores are approximately:

| Fault type | Precision | Recall |     F1 |
|------------|----------:|-------:|-------:|
| Ball       |    0.7333 | 0.9167 | 0.8148 |
| Inner Race |    1.0000 | 0.8000 | 0.8889 |
| Outer Race |    0.9200 | 0.8846 | 0.9020 |

The main confusion in this pooled result is between Outer Race and Ball.
Three Outer Race recordings were predicted as Ball. The model also
missed one Ball and one Inner Race recording.

## What the results suggest

HistGradientBoosting is the strongest candidate in this search by mean
outer-fold recording Macro F1. Its fold standard deviation is lower than
the other leading alternatives in the comparison table, which is useful
given the small number of recordings.

The difference between HistGradientBoosting and KNN is small: 0.8681
versus 0.8677 mean outer Macro F1. KNN has a higher mean balanced
accuracy, while HistGradientBoosting has lower fold variation. The
selected model is therefore a reasonable choice under the notebook’s
ranking rule, but it should not be described as overwhelmingly better
than KNN.

## Limitations

1.  **Limited independent recordings:** The training set contains 48
    faulty recordings, not 912 independent examples. The windows from
    one recording are correlated.
2.  **Class imbalance:** There are 12 Ball, 10 Inner Race and 26 Outer
    Race recordings. Balanced weighting helps during fitting but does
    not replace collecting more recordings for the smaller classes.
3.  **Budgeted randomized search:** Five parameter configurations were
    sampled per family/feature-set search. The winning parameters are
    the best found within this search budget, not a guaranteed global
    optimum.
4.  **Model-family selection optimism:** The parameters are tuned inside
    inner folds, but the family is chosen after comparing outer-fold
    results. The selected winner’s outer score can therefore be somewhat
    optimistic.
5.  **No isolated Stage 2 test score in this output:** The Stage 2
    tuning notebook does not use the supplied test CSVs. Stage 3 reports
    the complete cascade on the supplied test splits; those scores must
    not be presented as Stage 2-only accuracy.
6.  **No external cohort:** The results do not establish generalisation
    to new bearing units, machines, operating conditions or
    data-acquisition systems.
7.  **Small class support:** A small change in the prediction of one
    recording can noticeably change class-wise metrics.

## Files produced by Stage 2

`tuned_stage2_outputs.zip` contains:

- `models/stage2_best_fault_type_model.joblib`
- `reports/model_feature_set_ranking.csv`
- `reports/best_configuration_per_model_family.csv`
- `reports/outer_fold_metrics_all_candidates.csv`
- `reports/inner_random_search_history.csv`
- `reports/outer_group_fold_audit.csv`
- `reports/stage2_best_outer_oof_recording_predictions.csv`
- `reports/stage2_best_outer_oof_window_predictions.csv`
- Final full-data search records, fault-class counts, run metadata and
  figures.

The model bundle and selected outer out-of-fold recording predictions
are used by the tuned Stage 3 notebook.

## Stage 2 conclusion

The tuned Stage 2 experiment compares nine classifier families using a
nested, recording-aware search. HistGradientBoosting with the compact
15-feature set was selected, with a pooled out-of-fold recording Macro
F1 of 0.8686 and a mean outer-fold Macro F1 of 0.8681. Its results are
promising, although KNN was close and had a slightly higher mean
balanced accuracy. The remaining weakness is the small number of
independent recordings, especially for Ball and Inner Race. More
recordings from those fault types would provide stronger evidence than
simply increasing the hyperparameter search budget.
