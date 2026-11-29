# Stage 1 — Binary Bearing Classification

## What this stage is for

Stage 1 is the first decision in the bearing-diagnosis workflow. It
classifies each bearing recording as either **Normal** or **Faulty**.
The model uses vibration-derived signal features; the fault subtype is
not predicted at this stage.

This document describes the tuned experiment represented by
`stage1-with-tunning (1).ipynb` and the accompanying
`tuned_stage1_outputs.zip`. The original baseline notebook was not
modified. The tuned experiment should be presented as a separate
model-development run on the same CWRU data, not as a replacement for or
continuation of the baseline results.

## Data used

The notebook loads `cwru_train_1.csv` and `cwru_train_2.csv` as two
separate dataset versions. It does not stack them. The faulty training
windows are shared between the versions, while the Normal subset and
window construction differ. Keeping the versions separate avoids
counting the same faulty windows twice and lets the experiment show how
the model choice changes with the Normal data available.

| Dataset version | Class  | Windows | Original recordings |
|-----------------|--------|--------:|--------------------:|
| Dataset 1       | Normal |      47 |                   3 |
| Dataset 1       | Faulty |     912 |                  48 |
| Dataset 2       | Normal |      57 |                   3 |
| Dataset 2       | Faulty |     912 |                  48 |

The important unit for validation is the original recording, identified
by `File`, rather than an individual window. Multiple windows from one
recording are related observations and should not be split across
training and validation.

## Models and feature sets compared

Nine classifier families were included:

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

- `all_16_signal_features`: the 16 signal features used by this Stage 1
  notebook.
- `compact_10_time_spectral`: a 10-feature subset containing RMS,
  CrestFactor, Kurtosis, Skewness, SpectralCentroid, SpectralBandwidth,
  SpectralEntropy, LowBandPower, MidBandPower and HighBandPower.

For each model family and feature set, the notebook sampled five
hyperparameter configurations. The search was randomized and budgeted;
it was not an exhaustive search of every possible parameter combination.
XGBoost was available in the recorded run.

## Validation and model selection

The notebook used nested, recording-aware cross-validation:

- Outer validation: 3 grouped folds.
- Inner hyperparameter search: 2 grouped folds inside each outer
  training partition.
- Group identifier: `File`.
- Primary selection metric: recording-level Macro F1.
- Secondary metric: recording-level balanced accuracy.
- Fold-to-fold variation was also considered.

For each fold, windows were first predicted and then combined into one
majority-vote prediction per original recording. The fold audit reports
zero recording overlap in all outer folds. Each validation fold contains
17 recordings, including one Normal recording. This is a useful leakage
safeguard, but the small number of Normal recordings makes the estimate
fragile.

After comparing the outer-fold results, the selected family was searched
again using all available training recordings and the final estimator
was fitted on the full training set. The full-data search score is used
for fitting and parameter selection; it is not an independent
performance estimate.

## Selected models and tuned settings

| Dataset   | Selected family      | Feature set         | Outer mean recording Macro F1 | Fold SD | Mean recording balanced accuracy |
|-----------|----------------------|---------------------|------------------------------:|--------:|---------------------------------:|
| Dataset 1 | Decision Tree        | compact 10 features |                        0.8283 |  0.2974 |                           0.8333 |
| Dataset 2 | K-Nearest Neighbours | all 16 features     |                        1.0000 |  0.0000 |                           1.0000 |

The final full-training-data search selected these settings:

**Dataset 1 — Decision Tree** - Criterion: `entropy` - Maximum depth:
`8` - Maximum features: `sqrt` - Minimum samples per leaf: `8` - Minimum
samples to split: `2`

**Dataset 2 — K-Nearest Neighbours** - Neighbours: `7` - Distance power
(`p`): `2` (Euclidean distance) - Weights: `distance`

There is an important detail in Dataset 1: several model families
received identical outer-fold scores and identical pooled out-of-fold
Macro F1. Decision Tree is the selected entry in the ranking, but the
results do not show that it clearly outperformed all of those tied
families. The RBF SVM was lower in this comparison. Dataset 2’s KNN was
the clear top-ranked candidate in the recorded search.

## Out-of-fold results

The following metrics are calculated from the saved selected-model outer
out-of-fold recording predictions. Each of the 51 training recordings
receives a prediction from a model whose corresponding outer fold held
that recording out.

| Metric               | Dataset 1 | Dataset 2 |
|----------------------|----------:|----------:|
| Recordings evaluated |        51 |        51 |
| Accuracy             |    98.04% |   100.00% |
| Balanced accuracy    |    83.33% |   100.00% |
| Macro F1             |    0.8948 |    1.0000 |

The class-level results make the small Normal sample especially clear:

| Dataset | Actual class | Correct recordings | Total recordings |  Recall |
|---------|--------------|-------------------:|-----------------:|--------:|
| 1       | Normal       |                  2 |                3 |  66.67% |
| 1       | Faulty       |                 48 |               48 | 100.00% |
| 2       | Normal       |                  3 |                3 | 100.00% |
| 2       | Faulty       |                 48 |               48 | 100.00% |

Dataset 1’s pooled recording confusion matrix, with rows as actual
labels and columns as predictions in the order Normal, Faulty, is:

| Actual / predicted | Normal | Faulty |
|--------------------|-------:|-------:|
| Normal             |      2 |      1 |
| Faulty             |      0 |     48 |

Dataset 2’s corresponding matrix is:

| Actual / predicted | Normal | Faulty |
|--------------------|-------:|-------:|
| Normal             |      3 |      0 |
| Faulty             |      0 |     48 |

The fold-mean Macro F1 and pooled out-of-fold Macro F1 are different
summaries. For Dataset 1, the mean of the three fold Macro F1 values is
0.8283, while calculating Macro F1 once from all 51 pooled out-of-fold
recording predictions gives 0.8948. Both are retained because they
answer slightly different questions. The fold mean and its standard
deviation describe variation across the three folds; the pooled score
describes the combined out-of-fold predictions.

## What the results suggest

The models identify the Faulty recordings well in these grouped folds.
Dataset 2 produced perfect out-of-fold predictions, but that result is
based on only three independent Normal training recordings. It should
not be interpreted as evidence that the model will detect every new
Normal bearing or every unseen operating condition.

Dataset 1 is a useful reminder that overall accuracy alone can hide a
weakness in the Normal class: one of the three Normal recordings was
classified as Faulty. Its 98.04% accuracy therefore sits alongside a
lower 83.33% balanced accuracy and a Normal recall of 66.67%.

## Limitations

1.  **Very few Normal recordings:** Each training version has only three
    independent Normal recordings. This is the main limitation of Stage
    1 and makes Normal-class generalisation uncertain.
2.  **Small inner validation support:** With only three Normal groups,
    the two-fold inner search has limited independent examples on which
    to compare parameter settings.
3.  **Budgeted search:** Five random configurations were sampled for
    each family/feature-set search. The selected parameters are the best
    among the sampled candidates, not a proven global optimum.
4.  **Model-family selection optimism:** Hyperparameters are selected
    inside inner folds, but the winning family is chosen after comparing
    the outer-fold results. The reported winner’s outer score can
    therefore have some selection optimism.
5.  **No standalone Stage 1 test score in this output:** The tuned Stage
    1 notebook does not load the supplied test CSVs. The supplied test
    results are reported for the complete cascade in Stage 3, not as
    isolated Stage 1 test accuracy.
6.  **No external generalisation claim:** New bearing units, machines,
    loads, speeds and acquisition setups have not been independently
    validated.
7.  **Window counts are not independent sample counts:** The number of
    windows is much larger than the number of original recordings. The
    recordings, not the windows, determine how much independent evidence
    is available.

## Files produced by Stage 1

`tuned_stage1_outputs.zip` contains:

- `models/dataset_1_best_binary_model.joblib`
- `models/dataset_2_best_binary_model.joblib`
- `reports/model_feature_set_ranking.csv`
- `reports/best_configuration_per_model_family.csv`
- `reports/outer_fold_metrics_all_candidates.csv`
- `reports/inner_random_search_history.csv`
- `reports/outer_group_fold_audit.csv`
- `reports/dataset_1_best_outer_oof_recording_predictions.csv`
- `reports/dataset_2_best_outer_oof_recording_predictions.csv`
- Window-level out-of-fold predictions, final full-data search records,
  run metadata and confusion-matrix figures.

These model bundles and selected outer out-of-fold recording predictions
are the inputs required by the tuned Stage 3 notebook.

## Stage 1 conclusion

The tuned Stage 1 experiment compares nine model families using a
nested, recording-aware search and selects a separate binary classifier
for each dataset version. Dataset 1 selects a Decision Tree, while
Dataset 2 selects K-Nearest Neighbours. The out-of-fold results are
strong on the available recordings, but the Normal class is represented
by only three independent training recordings. The most useful next
improvement is not simply a larger search; it is collecting more Normal
recordings across a wider range of operating conditions and then
repeating the grouped evaluation.
