# CWRU Bearing Fault Detection Using Vibration Features

A three-stage machine-learning workflow for detecting bearing condition
and identifying the type of fault from vibration-derived signal
features.

The project is organised as two independently trained classifiers
followed by a hierarchical integration stage:

1.  **Stage 1 — Binary classification:** Normal vs Faulty.
2.  **Stage 2 — Fault-type classification:** Ball vs Inner Race vs Outer
    Race. This model is trained only on known faulty recordings.
3.  **Stage 3 — Hierarchical integration:** combines the Stage 1 and
    Stage 2 models to produce one of four final labels: Normal, Ball,
    Inner Race or Outer Race.

This README describes the **tuned experiment** with recording-aware
hyperparameter search. The earlier baseline notebooks are separate
experiments; their results should not be mixed with the tuned results
below.

------------------------------------------------------------------------

## Project at a glance

| Item                 | Description                                                                                                         |
|----------------------|---------------------------------------------------------------------------------------------------------------------|
| Dataset              | CWRU bearing vibration data supplied as window-level CSV files                                                      |
| Input representation | Numerical time-domain and frequency-domain signal features                                                          |
| Stage 1 target       | `Class`: Normal or Faulty                                                                                           |
| Stage 2 target       | `FaultType`: Ball, Inner Race or Outer Race                                                                         |
| Validation unit      | Original recording, grouped by `File`                                                                               |
| Model selection      | Nested, recording-aware cross-validation with a budgeted randomized parameter search                                |
| Classifiers compared | Logistic Regression, Decision Tree, Random Forest, Extra Trees, RBF SVM, KNN, HistGradientBoosting, XGBoost and MLP |
| Final output         | Four-class hierarchical diagnosis                                                                                   |

**Important:** the number of windows is not the number of independent
examples. Windows from the same original recording are related
observations, so the project groups by `File` during validation and
reports recording-level metrics as the main results.

## Results summary

The selected models and the main recording-level results are summarised
below. Stage 1 and Stage 2 results are out-of-fold training diagnostics.
Stage 3 results include the supplied test-split evaluation of the
complete cascade.

| Stage   | Dataset / evaluation                      | Selected model                       |    Accuracy | Balanced accuracy | Macro F1 |
|---------|-------------------------------------------|--------------------------------------|------------:|------------------:|---------:|
| Stage 1 | Dataset 1, pooled outer OOF               | Decision Tree                        |  **98.04%** |            83.33% |   0.8948 |
| Stage 1 | Dataset 2, pooled outer OOF               | KNN                                  | **100.00%** |           100.00% |   1.0000 |
| Stage 2 | Faulty training set, pooled outer OOF     | HistGradientBoosting                 |  **87.50%** |            86.71% |   0.8686 |
| Stage 3 | Dataset 1, supplied test, recording level | Decision Tree + HistGradientBoosting |  **92.31%** |            93.75% |   0.8810 |
| Stage 3 | Dataset 2, supplied test, recording level | KNN + HistGradientBoosting           |  **92.31%** |            75.00% |   0.7222 |

The Stage 3 test result is the end-to-end result to quote when
describing the complete four-class cascade. The two test versions are
related and small; they are not independent external test cohorts. The
supplied test files were also examined in earlier exploratory work, so
these figures should be described as results on the supplied splits, not
as an untouched external benchmark.

------------------------------------------------------------------------

## 1. Data overview

The EDA covered seven CSV files:

| File                       |  Rows | Columns | Original recordings |
|----------------------------|------:|--------:|--------------------:|
| `cwru_train_1.csv`         |   959 |      30 |                  51 |
| `cwru_test_1.csv`          |   247 |      30 |                  13 |
| `cwru_train_2.csv`         |   969 |      30 |                  51 |
| `cwru_test_2.csv`          |   125 |      30 |                  13 |
| `cwru_window_features.csv` | 1,206 |      30 |                  64 |
| `cwru_file_summary.csv`    |    64 |      17 |                  64 |
| `cwru_file_summary_2.csv`  |    64 |      19 |                  64 |

`cwru_window_features.csv` is a reference copy of Dataset 1 train plus
test; it is not an additional source of training rows.

### Dataset 1 and Dataset 2 are related versions

The two dataset versions must be treated as separate experiments, not
combined into a larger dataset:

- The same 48 faulty training recordings appear in both training
  versions.
- The same 12 faulty test recordings appear in both test versions.
- The Normal recordings are allocated differently. Dataset 1 trains on
  `97.mat`, `98.mat`, `99.mat` and tests on `100.mat`. Dataset 2 trains
  on `98.mat`, `99.mat`, `100.mat` and tests on `97.mat`.
- The window construction differs. Dataset 1 uses approximately 50%
  overlap in train and test. Dataset 2 uses approximately 50% overlap in
  training and non-overlapping windows in test.

The two test versions are therefore not two independent confirmations of
model performance.

### Training-set class distribution

**Stage 1 — binary classification**

| Dataset   | Class  | Windows | Original recordings |
|-----------|--------|--------:|--------------------:|
| Dataset 1 | Normal |      47 |                   3 |
| Dataset 1 | Faulty |     912 |                  48 |
| Dataset 2 | Normal |      57 |                   3 |
| Dataset 2 | Faulty |     912 |                  48 |

**Stage 2 — fault-type classification**

Only faulty recordings are used:

| Fault type | Training windows | Original recordings |
|------------|-----------------:|--------------------:|
| Ball       |              228 |                  12 |
| Inner Race |              190 |                  10 |
| Outer Race |              494 |                  26 |
| **Total**  |          **912** |              **48** |

### Data-quality observations

The EDA found:

- No exact duplicate rows in the seven CSV files.
- No positive or negative infinite values.
- No missing values in the 17 numerical signal features.
- No invalid class or fault-subtype labels in the four train/test files.
- No conflicting checked metadata within an original recording.
- The train and test schemas match within each dataset version.

Missing `FaultType` for Normal recordings and missing `OuterRacePos` for
recordings where it does not apply are expected metadata conditions, not
missing signal features.

### Feature policy

The original signal feature set contains 17 columns:

`RawRMS`, `RMS`, `StdDev`, `Variance`, `Peak`, `PeakToPeak`,
`CrestFactor`, `Kurtosis`, `Skewness`, `MAV`, `DominantFrequency`,
`SpectralCentroid`, `SpectralBandwidth`, `SpectralEntropy`,
`LowBandPower`, `MidBandPower`, and `HighBandPower`.

The initial signal-only modelling policy excludes identifiers, labels,
fault metadata, window identifiers and operating-condition metadata from
the input features. This avoids giving the classifier information that
would not represent the vibration signal itself and reduces the risk of
dataset-specific shortcuts.

------------------------------------------------------------------------

## 2. Stage 1 — Binary classification

### Objective

Predict whether a bearing recording is **Normal** or **Faulty**. Stage 1
does not identify the fault subtype.

### Models compared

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

Two feature sets were tested:

- `all_16_signal_features`
- `compact_10_time_spectral`

Five randomized hyperparameter configurations were sampled for each
model-family and feature-set search. This is a budgeted search, not an
exhaustive search over every possible parameter combination.

### Validation design

- Outer validation: 3 recording-grouped folds.
- Inner hyperparameter search: 2 recording-grouped folds.
- Group: `File`.
- Primary selection metric: recording-level Macro F1.
- Secondary metric: recording-level balanced accuracy.
- Window predictions are aggregated by majority vote to produce
  recording-level predictions.

The saved fold audit reports zero recording overlap in every outer fold.
Each validation fold contains 17 recordings, including one Normal
recording.

### Selected models

| Dataset   | Selected model           | Feature set            | Selected hyperparameters                                                                             |
|-----------|--------------------------|------------------------|------------------------------------------------------------------------------------------------------|
| Dataset 1 | **Decision Tree**        | Compact 10 features    | `criterion=entropy`, `max_depth=8`, `max_features=sqrt`, `min_samples_leaf=8`, `min_samples_split=2` |
| Dataset 2 | **K-Nearest Neighbours** | All 16 signal features | `n_neighbors=7`, `p=2` (Euclidean distance), `weights=distance`                                      |

For Dataset 1, several model families tied on the reported outer-fold
scores. Decision Tree is the selected ranked entry, but the experiment
does not establish that it is clearly better than every tied family.

### Out-of-fold recording-level performance

| Metric                                 |  Dataset 1 |   Dataset 2 |
|----------------------------------------|-----------:|------------:|
| Recordings evaluated                   |         51 |          51 |
| Accuracy                               | **98.04%** | **100.00%** |
| Balanced accuracy                      |     83.33% |     100.00% |
| Pooled Macro F1                        |     0.8948 |      1.0000 |
| Mean outer-fold Macro F1               |     0.8283 |      1.0000 |
| Outer-fold Macro F1 standard deviation |     0.2974 |      0.0000 |

Class-wise recall:

| Dataset   | Normal recall |   Faulty recall |
|-----------|--------------:|----------------:|
| Dataset 1 |  66.67% (2/3) | 100.00% (48/48) |
| Dataset 2 | 100.00% (3/3) | 100.00% (48/48) |

The pooled out-of-fold score and the mean of fold scores are different
summaries. Both are reported to show the overall out-of-fold predictions
and the variation across folds.

**Interpretation:** Dataset 1 classified one of its three Normal
recordings as Faulty. Dataset 2 classified all 51 training recordings
correctly in its outer out-of-fold predictions, but the Normal class is
represented by only three independent recordings. The perfect score is
therefore not evidence of reliable performance on all unseen Normal
operating conditions.

The tuned Stage 1 notebook does not load the supplied test CSVs for a
separate binary test score. The test results in this README are reported
for the complete Stage 3 cascade.

------------------------------------------------------------------------

## 3. Stage 2 — Multiclass fault-type classification

### Objective

For a sample already known to be faulty, predict whether the fault is
**Ball**, **Inner Race** or **Outer Race**. Stage 2 is trained
independently of Stage 1 and uses only rows with `Class == "Faulty"`.

### Models compared

The same nine classifier families were compared:

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees
- RBF Support Vector Machine
- K-Nearest Neighbours
- Histogram-based Gradient Boosting
- XGBoost
- Neural Network (MLP)

Two feature sets were tested: all 17 signal features and a compact
15-feature set without `StdDev` and `Variance`. Five randomized
hyperparameter configurations were sampled per model-family and
feature-set search.

Oversampling, where used for KNN and MLP, was performed within the
current training fold rather than before cross-validation.

### Validation design

- Outer validation: 5 recording-grouped folds.
- Inner hyperparameter search: 3 recording-grouped folds.
- Group: `File`.
- Primary selection metric: recording-level Macro F1.
- Secondary metric: recording-level balanced accuracy.
- Every outer validation fold contains Ball, Inner Race and Outer Race
  recordings.
- The saved audit reports zero recording overlap.

### Model comparison

Best feature-set result for each model family, ranked by mean outer-fold
recording Macro F1:

| Rank | Model family             | Mean outer Macro F1 | Fold SD | Mean outer balanced accuracy |
|-----:|--------------------------|--------------------:|--------:|-----------------------------:|
|    1 | **HistGradientBoosting** |          **0.8681** |  0.0430 |                       0.8678 |
|    2 | K-Nearest Neighbours     |              0.8677 |  0.0875 |                   **0.8789** |
|    3 | Neural Network (MLP)     |              0.8195 |  0.1217 |                       0.8311 |
|    4 | XGBoost                  |              0.8157 |  0.0969 |                       0.8122 |
|    5 | Extra Trees              |              0.7984 |  0.1029 |                       0.8178 |
|    6 | Random Forest            |              0.7925 |  0.1607 |                       0.8122 |
|    7 | Logistic Regression      |              0.7666 |  0.1417 |                       0.7844 |
|    8 | Decision Tree            |              0.7526 |  0.0359 |                       0.7967 |
|    9 | RBF SVM                  |              0.7482 |  0.1427 |                       0.7656 |

HistGradientBoosting has the highest mean outer-fold Macro F1 and lower
fold variation than KNN. KNN has a slightly higher mean balanced
accuracy. The difference between the top two Macro F1 values is small,
so HistGradientBoosting is the selected candidate under the stated
ranking rule, not an overwhelming winner.

### Selected model

**HistGradientBoosting**, using the 15-feature set without `StdDev` and
`Variance`.

Final full-training-data search settings:

| Parameter           |          Selected value |
|---------------------|------------------------:|
| `learning_rate`     |                    0.08 |
| `max_iter`          |                     240 |
| `max_leaf_nodes`    |                       7 |
| `min_samples_leaf`  |                      30 |
| `l2_regularization` | approximately 0.0001153 |

### Out-of-fold recording-level performance

| Metric                                 |     Result |
|----------------------------------------|-----------:|
| Recordings evaluated                   |         48 |
| Accuracy                               | **87.50%** |
| Balanced accuracy                      |     86.71% |
| Pooled Macro F1                        | **0.8686** |
| Mean outer-fold Macro F1               |     0.8681 |
| Outer-fold Macro F1 standard deviation |     0.0430 |
| Mean outer-fold balanced accuracy      |     0.8678 |

Class-wise pooled out-of-fold F1:

| Fault type | Precision | Recall |     F1 |
|------------|----------:|-------:|-------:|
| Ball       |    0.7333 | 0.9167 | 0.8148 |
| Inner Race |    1.0000 | 0.8000 | 0.8889 |
| Outer Race |    0.9200 | 0.8846 | 0.9020 |

The main confusion in the pooled out-of-fold results is between Outer
Race and Ball: three Outer Race recordings were predicted as Ball.

The Stage 2 tuning notebook does not report a separate standalone test
score. Its role in the full test evaluation is measured through Stage 3.

------------------------------------------------------------------------

## 4. Stage 3 — Hierarchical integration

### How the cascade works

Stage 3 connects the independently trained models:

``` text
Vibration signal features
          |
          v
Stage 1: Normal or Faulty?
          |
      +---+---+
      |       |
   Normal   Faulty
      |       |
      |       v
      |   Stage 2: Fault type
      |   Ball / Inner Race / Outer Race
      |       |
      +---+---+
          |
          v
Final four-class prediction
Normal / Ball / Inner Race / Outer Race
```

A Normal prediction from Stage 1 is returned directly. Only samples
predicted as Faulty are passed to Stage 2. Window-level predictions are
combined by majority vote to produce a recording-level result.

### Models connected

| Evaluation version | Stage 1 model                      | Stage 2 model                             |
|--------------------|------------------------------------|-------------------------------------------|
| Dataset 1          | Decision Tree, compact 10 features | HistGradientBoosting, compact 15 features |
| Dataset 2          | KNN, all 16 signal features        | HistGradientBoosting, compact 15 features |

Stage 3 does not conduct another hyperparameter search. It loads the
selected Stage 1 and Stage 2 model bundles and their saved outer
out-of-fold predictions.

### Cross-fitted development diagnostics

| Dataset   | Recordings | Accuracy | Balanced accuracy | Macro F1 |
|-----------|-----------:|---------:|------------------:|---------:|
| Dataset 1 |         51 |   86.27% |            81.70% |   0.8441 |
| Dataset 2 |         51 |   88.24% |            90.03% |   0.9014 |

These results combine the selected outer out-of-fold predictions from
both stages. They are development diagnostics, not an untouched final
benchmark. The model families were selected after candidate comparisons,
which can introduce selection optimism.

### Supplied test-split results — window level

| Dataset   | Windows | Accuracy | Balanced accuracy | Macro F1 |
|-----------|--------:|---------:|------------------:|---------:|
| Dataset 1 |     247 |   81.38% |            80.04% |   0.7472 |
| Dataset 2 |     125 |   85.60% |            63.33% |   0.6382 |

### Supplied test-split results — recording level

| Dataset   | Recordings | Correct |   Accuracy | Balanced accuracy |   Macro F1 |
|-----------|-----------:|--------:|-----------:|------------------:|-----------:|
| Dataset 1 |         13 |      12 | **92.31%** |        **93.75%** | **0.8810** |
| Dataset 2 |         13 |      12 | **92.31%** |        **75.00%** | **0.7222** |

Both versions have 12 correct predictions out of 13 recordings. Dataset
1 has the stronger balanced accuracy and Macro F1. Dataset 2 has the
same overall accuracy but lower class-balanced performance.

### Recording-level error analysis

| Dataset   | Recording | Actual | Final prediction | Explanation                                                               |
|-----------|-----------|--------|------------------|---------------------------------------------------------------------------|
| Dataset 1 | `186.mat` | Ball   | Normal           | All 19 windows were predicted Normal by Stage 1, so none reached Stage 2. |
| Dataset 2 | `97.mat`  | Normal | Ball             | All 5 windows were predicted Faulty by Stage 1 and sent to Stage 2.       |

These errors show why the whole cascade must be evaluated. A Stage 1
false negative prevents Stage 2 from examining a faulty recording. A
Stage 1 false positive sends a Normal recording to a model trained only
on faulty examples.

------------------------------------------------------------------------

## 5. Validation and model-selection notes

The project uses recording-aware validation rather than randomly
splitting individual windows.

- **Stage 1:** 3 outer grouped folds and 2 inner grouped folds.
- **Stage 2:** 5 outer grouped folds and 3 inner grouped folds.
- **Grouping:** original recording identifier, `File`.
- **Primary metric:** recording-level Macro F1.
- **Supporting metrics:** balanced accuracy, class-wise precision/recall
  and fold variation.
- **Aggregation:** majority vote over windows to obtain a
  recording-level prediction.
- **Search budget:** five randomized hyperparameter configurations per
  model-family and feature-set search.

The outer-fold audits report no recording overlap between training and
validation groups. Stage 2’s outer validation folds each contain all
three fault types.

Nested tuning reduces the risk of selecting parameters on the same data
used for their evaluation. However, the winning model family is selected
after comparing outer-fold results, so some model-selection optimism can
remain. A new, untouched external cohort is needed for a stronger
generalisation estimate.

------------------------------------------------------------------------

## 6. Repository and output files

A practical project layout is:

``` text
CWRU-Bearing-Fault-Detection/
|
|-- data/
|   |-- cwru_train_1.csv
|   |-- cwru_test_1.csv
|   |-- cwru_train_2.csv
|   |-- cwru_test_2.csv
|   |-- cwru_window_features.csv
|   |-- cwru_file_summary.csv
|   `-- cwru_file_summary_2.csv
|
|-- notebooks/
|   |-- 01_Stage1_Binary_Hyperparameter_Tuning.ipynb
|   |-- 02_Stage2_Multiclass_Hyperparameter_Tuning.ipynb
|   `-- 03_Stage3_Tuned_Hierarchical_Integration.ipynb
|
|-- tuned_stage1_outputs/
|   |-- models/
|   `-- reports/
|
|-- tuned_stage2_outputs/
|   |-- models/
|   `-- reports/
|
|-- stage3_outputs/
|   |-- reports/
|   `-- figures/
|
`-- README.md
```

The exact notebook filenames can differ from the example names above;
use the filenames in your downloaded package.

### Important Stage 1 outputs

- `models/dataset_1_best_binary_model.joblib`
- `models/dataset_2_best_binary_model.joblib`
- `reports/model_feature_set_ranking.csv`
- `reports/best_configuration_per_model_family.csv`
- `reports/outer_fold_metrics_all_candidates.csv`
- `reports/inner_random_search_history.csv`
- `reports/outer_group_fold_audit.csv`
- Selected outer out-of-fold window and recording prediction files.

### Important Stage 2 outputs

- `models/stage2_best_fault_type_model.joblib`
- `reports/model_feature_set_ranking.csv`
- `reports/best_configuration_per_model_family.csv`
- `reports/outer_fold_metrics_all_candidates.csv`
- `reports/inner_random_search_history.csv`
- `reports/outer_group_fold_audit.csv`
- `reports/stage2_best_outer_oof_recording_predictions.csv`
- `reports/stage2_best_outer_oof_window_predictions.csv`

### Important Stage 3 outputs

- `reports/hierarchical_outer_oof_metrics.csv`
- `reports/hierarchical_test_metrics.csv`
- Dataset-specific recording-level outer OOF predictions.
- Dataset-specific recording-level test predictions.
- Window-level test predictions.
- `reports/test_recording_error_analysis.csv`
- Confusion-matrix figures.
- `reports/run_manifest.json`

Keep the Stage 1 and Stage 2 output archives with the corresponding
notebook versions. Stage 3 needs the selected model bundles and the
saved outer out-of-fold recording predictions from the tuned runs; model
files alone are not sufficient for the cross-fitted development
diagnostic.

------------------------------------------------------------------------

## 7. How to run the notebooks

The workflow should be run in this order.

### Step 1 — Run Stage 1

1.  Make `cwru_train_1.csv` and `cwru_train_2.csv` available to the
    notebook.
2.  Run the Stage 1 tuned notebook from top to bottom.
3.  Check the outer-fold audit and model-family ranking.
4.  Keep the generated `tuned_stage1_outputs.zip`.

### Step 2 — Run Stage 2

1.  Make the same training CSV files available.
2.  Run the Stage 2 tuned notebook from top to bottom.
3.  Check the faulty-only data audit, outer-fold audit and model
    ranking.
4.  Keep the generated `tuned_stage2_outputs.zip`.

### Step 3 — Run Stage 3

1.  Make `cwru_test_1.csv` and `cwru_test_2.csv` available.
2.  Attach or extract the tuned Stage 1 and Stage 2 output archives.
3.  Confirm that Stage 3 has selected the intended tuned model bundles
    and their matching OOF prediction files.
4.  Run the notebook from top to bottom.
5.  Review the recording-level metrics, confusion matrices and
    `test_recording_error_analysis.csv`.

Do not mix baseline model archives with tuned model archives. If a model
bundle is replaced, its matching feature columns and OOF prediction
files must also come from the same experiment.

------------------------------------------------------------------------

## 8. Limitations and interpretation

The results are promising for the supplied CWRU recordings, but several
limits matter when interpreting them.

1.  **Very few Normal recordings:** Each training version has only three
    independent Normal recordings. This is the main limitation for Stage
    1 and the complete cascade. Dataset 2’s 100% Stage 1 out-of-fold
    score is based on those three Normal recordings.
2.  **Fault-type class imbalance:** Stage 2 has 12 Ball, 10 Inner Race
    and 26 Outer Race recordings. The smaller classes need more
    independent examples.
3.  **Windows are correlated:** There are many window rows, but the
    effective independent sample count is the number of original
    recordings. Grouped validation prevents recording overlap; it cannot
    create additional independent recordings.
4.  **Budgeted hyperparameter search:** Five randomized candidates were
    sampled for each family/feature-set search. The selected settings
    are the best among the sampled candidates, not a guarantee of a
    global optimum.
5.  **Model-family selection optimism:** Choosing the final family after
    comparing outer-fold results can still make the reported winner
    somewhat optimistic. A separate untouched test cohort is needed for
    a stronger final estimate.
6.  **Small and related supplied test sets:** Each test version has 13
    recordings, and both versions share the same original faulty test
    recordings. They are not independent test cohorts.
7.  **Earlier test exploration:** The supplied test files were inspected
    during earlier EDA and exploratory work. The Stage 3 metrics should
    be called supplied-split results, not an untouched external
    benchmark.
8.  **Operating-condition generalisation:** The current study does not
    establish performance on new bearing units, machines, loads, speeds
    or acquisition systems.
9.  **Software compatibility:** The tuned run metadata records Python
    3.13.16, scikit-learn 1.6.1 and XGBoost 3.4.1. Joblib model loading
    should use compatible versions; otherwise, retrain and revalidate in
    the target environment.

### What would strengthen the next version

The most valuable next step is to collect additional independent Normal
recordings, followed by more Ball and Inner Race recordings. The final
frozen cascade should then be evaluated on a genuinely new set of
bearing recordings, ideally covering operating conditions not
represented in the current training data.

------------------------------------------------------------------------

## 9. Conclusion

This project implements a complete three-stage workflow for CWRU
bearing-condition classification. Stage 1 selects a Decision Tree for
Dataset 1 and KNN for Dataset 2 to separate Normal from Faulty
recordings. Stage 2 selects HistGradientBoosting to distinguish Ball,
Inner Race and Outer Race faults. Stage 3 connects these independently
trained models and evaluates the final four-class cascade.

The tuned Stage 1 out-of-fold results reach 98.04% accuracy for Dataset
1 and 100.00% for Dataset 2. Stage 2 reaches 87.50% recording-level
out-of-fold accuracy and a pooled Macro F1 of 0.8686. The complete Stage
3 cascade reaches 92.31% recording-level accuracy on each supplied test
version, with Dataset 1 achieving 93.75% balanced accuracy and 0.8810
Macro F1, and Dataset 2 achieving 75.00% balanced accuracy and 0.7222
Macro F1.

The results show that a hierarchical approach can identify bearing
condition and fault type using the available signal features. They also
show why accuracy must be read alongside balanced accuracy, Macro F1 and
error analysis. Because the number of independent Normal recordings is
very small and the supplied test versions are related, this work should
be treated as a research prototype on the available CWRU data—not as
evidence of deployment-ready performance on unseen machines.

## Reproducibility

The recorded tuned run metadata lists Python 3.13.16, scikit-learn 1.6.1
and XGBoost 3.4.1. Use compatible package versions when loading the
saved Joblib artifacts. The Stage 1 and Stage 2 model bundles, search
histories, outer-fold audits and out-of-fold predictions should be
retained alongside the notebooks so that the final Stage 3 results can
be traced back to the exact models used.
