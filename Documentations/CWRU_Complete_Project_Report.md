# CWRU Bearing Fault Detection — Complete Project Report

## Project overview

This project develops a three-part machine-learning workflow for
classifying bearing condition from vibration-derived signal features.
The workflow has two independently trained classifiers and a final
integration step:

- **Stage 1 — Binary classification:** Normal or Faulty.
- **Stage 2 — Fault-type classification:** Ball, Inner Race or Outer
  Race, trained only on known faulty recordings.
- **Stage 3 — Hierarchical integration:** connects the selected models
  and returns one of four final labels: Normal, Ball, Inner Race or
  Outer Race.

The project includes an original baseline experiment and a separate
tuned experiment. The original baseline notebooks were not changed by
the tuned work. This report focuses on the tuned notebooks and the
uploaded tuned output archives.



## Data and validation principles

The two CWRU training CSV versions are treated separately in Stage 1.
Their faulty windows are shared, while the Normal subsets and window
construction differ. The versions are not stacked.

Stage 2 verifies that the faulty subsets match and uses the common
faulty training set once. Its target is `FaultType`.

All three stages use the original recording identifier (`File`) to keep
windows from the same recording together during validation. This is
important because windows from one source recording are related
observations. Treating every window as independent would risk leakage
and could make validation scores look stronger than they are.

The supplied test splits were not used for hyperparameter selection.
However, these test files were examined in earlier exploratory work in
the project, so the final test metrics must be described as
supplied-split diagnostics rather than a completely untouched external
benchmark.

## Stage 1 — Normal versus Faulty

### Training data

| Dataset   | Normal windows / recordings | Faulty windows / recordings |
|-----------|----------------------------:|----------------------------:|
| Dataset 1 |                      47 / 3 |                    912 / 48 |
| Dataset 2 |                      57 / 3 |                    912 / 48 |

### Tuning design

Nine model families were compared: Logistic Regression, Decision Tree,
Random Forest, Extra Trees, RBF SVM, KNN, HistGradientBoosting, XGBoost
and MLP. Two feature sets were evaluated. Five randomized parameter
configurations were sampled per family and feature-set search.

The notebook used three outer recording-grouped folds and two inner
grouped folds. The primary selection metric was recording-level Macro
F1, with balanced accuracy and fold variation also considered.

### Selected models

| Dataset   | Selected model | Feature set            | Final full-data selected parameters                              |
|-----------|----------------|------------------------|------------------------------------------------------------------|
| Dataset 1 | Decision Tree  | 10-feature compact set | entropy; max depth 8; max features sqrt; min leaf 8; min split 2 |
| Dataset 2 | KNN            | 16 signal features     | 7 neighbours; Euclidean distance; distance weighting             |

For Dataset 1, several families tied on the reported outer-fold scores.
Decision Tree is the selected ranked entry, but the comparison does not
establish a unique performance advantage over the tied families.

### Out-of-fold recording results

| Metric                   | Dataset 1 | Dataset 2 |
|--------------------------|----------:|----------:|
| Recordings               |        51 |        51 |
| Accuracy                 |    98.04% |   100.00% |
| Balanced accuracy        |    83.33% |   100.00% |
| Pooled Macro F1          |    0.8948 |    1.0000 |
| Mean outer-fold Macro F1 |    0.8283 |    1.0000 |
| Outer-fold Macro F1 SD   |    0.2974 |    0.0000 |

Dataset 1 correctly classified 2 of 3 Normal recordings and all 48
Faulty recordings. Dataset 2 correctly classified all 3 Normal and all
48 Faulty recordings in its selected outer out-of-fold predictions.

The perfect Dataset 2 result must be interpreted cautiously: there are
only three independent Normal training recordings. It is not strong
evidence that all future Normal operating conditions will be recognised.

## Stage 2 — Ball versus Inner Race versus Outer Race

### Training data

| Fault type | Windows | Original recordings |
|------------|--------:|--------------------:|
| Ball       |     228 |                  12 |
| Inner Race |     190 |                  10 |
| Outer Race |     494 |                  26 |
| **Total**  | **912** |              **48** |

### Tuning design

The same nine model families were compared over two feature sets. Five
randomized configurations were sampled per family and feature-set
search. The notebook used five outer recording-grouped folds and three
inner grouped folds. Every outer validation fold contained all three
fault classes, and the saved fold audit reports zero recording overlap.

### Selected model

HistGradientBoosting was selected with the 15-feature compact set that
removes `StdDev` and `Variance`.

The final full-data search selected a learning rate of 0.08, 240
iterations, 7 maximum leaf nodes, 30 minimum samples per leaf and L2
regularisation of approximately 0.0001153.

### Model-family comparison

| Rank | Family               | Mean outer Macro F1 | Fold SD | Mean outer balanced accuracy |
|-----:|----------------------|--------------------:|--------:|-----------------------------:|
|    1 | HistGradientBoosting |              0.8681 |  0.0430 |                       0.8678 |
|    2 | KNN                  |              0.8677 |  0.0875 |                       0.8789 |
|    3 | MLP                  |              0.8195 |  0.1217 |                       0.8311 |
|    4 | XGBoost              |              0.8157 |  0.0969 |                       0.8122 |
|    5 | Extra Trees          |              0.7984 |  0.1029 |                       0.8178 |
|    6 | Random Forest        |              0.7925 |  0.1607 |                       0.8122 |
|    7 | Logistic Regression  |              0.7666 |  0.1417 |                       0.7844 |
|    8 | Decision Tree        |              0.7526 |  0.0359 |                       0.7967 |
|    9 | RBF SVM              |              0.7482 |  0.1427 |                       0.7656 |

HistGradientBoosting had the highest mean outer-fold Macro F1 and lower
fold variation than KNN. KNN had a slightly higher mean balanced
accuracy. The difference in Macro F1 between the top two candidates is
small, so the selected HistGradientBoosting model should be described as
the top candidate under the stated ranking rule, not as an overwhelming
winner.

### Out-of-fold recording results

| Metric                            | Result |
|-----------------------------------|-------:|
| Recordings                        |     48 |
| Accuracy                          | 87.50% |
| Balanced accuracy                 | 86.71% |
| Pooled Macro F1                   | 0.8686 |
| Mean outer-fold Macro F1          | 0.8681 |
| Outer-fold Macro F1 SD            | 0.0430 |
| Mean outer-fold balanced accuracy | 0.8678 |

The pooled confusion matrix shows 11/12 Ball, 8/10 Inner Race and 23/26
Outer Race recordings correctly classified. Some Outer Race recordings
were predicted as Ball, which is the clearest error pattern in this OOF
result.

## Stage 3 — Complete four-class cascade

### Models connected

| Dataset   | Stage 1 model                      | Stage 2 model                             |
|-----------|------------------------------------|-------------------------------------------|
| Dataset 1 | Decision Tree, compact 10 features | HistGradientBoosting, compact 15 features |
| Dataset 2 | KNN, all 16 features               | HistGradientBoosting, compact 15 features |

Stage 3 applies Stage 1 first. Only windows predicted as Faulty are sent
to Stage 2. The final recording prediction is obtained by majority
voting over the window-level four-class predictions.

### Cross-fitted development diagnostics

| Dataset   | Recordings | Accuracy | Balanced accuracy | Macro F1 |
|-----------|-----------:|---------:|------------------:|---------:|
| Dataset 1 |         51 |   86.27% |            81.70% |   0.8441 |
| Dataset 2 |         51 |   88.24% |            90.03% |   0.9014 |

These results join the selected outer out-of-fold predictions from both
stages. They are useful for understanding the cascade on training
recordings, but they are not an untouched final benchmark. The
stage-level families were selected after candidate comparisons, which
introduces some selection optimism.

### Supplied test-split results

| Dataset   | Level     | Samples |   Accuracy | Balanced accuracy |   Macro F1 |
|-----------|-----------|--------:|-----------:|------------------:|-----------:|
| Dataset 1 | Window    |     247 |     81.38% |            80.04% |     0.7472 |
| Dataset 1 | Recording |      13 | **92.31%** |        **93.75%** | **0.8810** |
| Dataset 2 | Window    |     125 |     85.60% |            63.33% |     0.6382 |
| Dataset 2 | Recording |      13 | **92.31%** |        **75.00%** | **0.7222** |

At the recording level, each test version has 12 correct predictions out
of 13. Dataset 1 has a stronger balanced accuracy and Macro F1. Dataset
2’s lower balanced accuracy and Macro F1 show why accuracy alone is not
sufficient.

### Error analysis

| Dataset   | Recording | Actual | Predicted | Explanation                                                                                  |
|-----------|-----------|--------|-----------|----------------------------------------------------------------------------------------------|
| Dataset 1 | `186.mat` | Ball   | Normal    | All 19 windows were classified as Normal by Stage 1, so none reached Stage 2.                |
| Dataset 2 | `97.mat`  | Normal | Ball      | All 5 windows were classified as Faulty by Stage 1 and sent to Stage 2, which assigned Ball. |

This illustrates the main risk in a cascade. A Stage 1 false negative
prevents Stage 2 from seeing a faulty sample. A Stage 1 false positive
sends a Normal sample into a classifier trained only on faulty examples.

## Overall interpretation

The project now has a complete model-development and integration
workflow. The tuned experiments compare nine classifier families, use
grouped nested hyperparameter search, preserve out-of-fold predictions
and audits, select final models, and evaluate the complete four-class
cascade.

The strongest results should be reported at the recording level. Stage 1
Dataset 2 has a perfect 51-recording OOF result, but only three Normal
recordings support that score. Stage 2 reaches a pooled OOF Macro F1 of
0.8686 across 48 faulty recordings. The final cascade reaches 92.31%
recording accuracy on each supplied test version, but the balanced
accuracy and Macro F1 differ, particularly for Dataset 2.

These results support the project as a promising CWRU bearing-fault
classification study. They do not prove performance on unseen bearing
units or real-world operating conditions.

## Limitations that apply to the whole project

1.  **Normal data is scarce:** There are only three independent Normal
    training recordings per dataset version. This limits the reliability
    of Stage 1 and therefore the complete cascade.
2.  **The faulty classes are imbalanced:** Stage 2 has 12 Ball, 10 Inner
    Race and 26 Outer Race recordings.
3.  **The number of windows can be misleading:** Overlapping or nearby
    windows from one recording are not independent examples.
    Recording-grouped validation reduces leakage but cannot create more
    independent data.
4.  **Hyperparameter search is limited:** Five randomized candidates
    were sampled per family/feature-set search. A larger search might
    find different parameters, but it could also overfit the validation
    process.
5.  **Model selection can be optimistic:** The winning model family is
    chosen after comparing outer-fold results. Nested parameter tuning
    helps, but a separate untouched external cohort is still needed for
    a stronger final estimate.
6.  **The supplied test sets are small and related:** Each contains 13
    recordings, and the two versions share the same underlying faulty
    test recordings. They are not independent replications.
7.  **The supplied test files were explored earlier:** Their scores
    should be labelled as supplied-split results, not as a completely
    untouched benchmark.
8.  **External generalisation is unknown:** The current results do not
    establish performance on new bearing units, machines, speeds, loads
    or acquisition systems.
9.  **Software versions matter:** The recorded tuned runs used Python
    3.13.16, scikit-learn 1.6.1 and XGBoost 3.4.1. Keep compatible
    versions when loading the Joblib models or retrain and revalidate in
    the target environment.
