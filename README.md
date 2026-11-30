# CWRU Bearing Fault Detection

A three-stage machine-learning workflow for detecting bearing condition
and identifying the fault type from vibration-derived signal features.

The project uses two independently trained classifiers followed by a
hierarchical decision stage:

1.  **Stage 1 — Binary classification:** predicts whether a bearing is
    `Normal` or `Faulty`.
2.  **Stage 2 — Fault-type classification:** for samples known or
    predicted to be faulty, predicts `Ball`, `Inner Race`, or
    `Outer Race`.
3.  **Stage 3 — Hierarchical integration:** routes a sample through
    Stage 1 first and calls Stage 2 only when Stage 1 predicts `Faulty`.
    The final output is one of `Normal`, `Ball`, `Inner Race`, or
    `Outer Race`.

This repository contains the tuned experiment notebooks, supporting
documentation, and saved output archives. The README describes the tuned
workflow. Earlier baseline experiments should be kept separate from the
tuned results.

------------------------------------------------------------------------

## Repository structure

The README is aligned with the repository tree supplied for this
project:

``` text
CWRU_FaultDetections/
|
|-- Documentations/
|   |-- 01_Stage1_Binary_Classification_Documentation.md
|   |-- 02_Stage2_Multiclass_Classification_Documentation.md
|   |-- 03_Stage3_Hierarchical_Integration_Documentation.md
|   |-- CWRU_Complete_Project_Report.md
|   `-- CWRU_EDA_Analysis_and_Model_Training_Report.md
|
|-- Notebooks/
|   |-- exp-data-analysis.ipynb
|   |-- stage1-with-tunning.ipynb
|   |-- stage2-withtunning.ipynb
|   `-- stage3-updated.ipynb
|
|-- Outputs/
|   |-- archive.zip
|   `-- stage3_outputs.zip
|
`-- repo_tree.txt
```

### What each folder contains

| Path                                  | Purpose                                                                                                                                                                    |
|---------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `Documentations/`                     | Stage-wise methodology, results, limitations, EDA findings, and the consolidated project report.                                                                           |
| `Notebooks/exp-data-analysis.ipynb`   | Exploratory data analysis and dataset checks.                                                                                                                              |
| `Notebooks/stage1-with-tunning.ipynb` | Nested recording-grouped hyperparameter tuning for Normal/Faulty classification.                                                                                           |
| `Notebooks/stage2-withtunning.ipynb`  | Nested recording-grouped hyperparameter tuning for the three fault classes.                                                                                                |
| `Notebooks/stage3-updated.ipynb`      | Loads the selected tuned model bundles, joins out-of-fold predictions, and evaluates the complete four-class cascade.                                                      |
| `Outputs/archive.zip`                 | Saved model/training artifacts archive. Extract and verify its contents before using it as a Stage 3 input.                                                                |
| `Outputs/stage3_outputs.zip`          | Saved Stage 3 evaluation outputs, such as metrics, predictions, reports, and figures. This is an output archive, not a substitute for the Stage 1/Stage 2 model artifacts. |

The supplied repository tree does **not** show a `data/` folder, a
`requirements.txt`, a Python package under `src/`, or a separate API/web
application. The workflow is currently notebook-based. The model-use
example below shows how to load the saved model bundles directly from
Python.

------------------------------------------------------------------------

## Project results at a glance

The following results are taken from the tuned experiment documentation
and output reports.

**Stage 1 and Stage 2 values are pooled outer out-of-fold (OOF) training
results. Stage 3 values are end-to-end results on the supplied test
splits.** They are different evaluation settings and should not be
compared as though they came from the same test set.

| Stage               | Evaluation                             | Selected model(s)                    |    Accuracy | Balanced accuracy | Macro F1 |
|---------------------|----------------------------------------|--------------------------------------|------------:|------------------:|---------:|
| Stage 1 — Dataset 1 | Pooled outer OOF, 51 recordings        | Decision Tree                        |  **98.04%** |            83.33% |   0.8948 |
| Stage 1 — Dataset 2 | Pooled outer OOF, 51 recordings        | K-Nearest Neighbours                 | **100.00%** |           100.00% |   1.0000 |
| Stage 2             | Pooled outer OOF, 48 faulty recordings | HistGradientBoosting                 |  **87.50%** |            86.71% |   0.8686 |
| Stage 3 — Dataset 1 | Supplied test, 13 recordings           | Decision Tree + HistGradientBoosting |  **92.31%** |            93.75% |   0.8810 |
| Stage 3 — Dataset 2 | Supplied test, 13 recordings           | KNN + HistGradientBoosting           |  **92.31%** |            75.00% |   0.7222 |

### Selected models

| Stage   | Dataset                    | Model                | Feature set                          |
|---------|----------------------------|----------------------|--------------------------------------|
| Stage 1 | Dataset 1                  | Decision Tree        | `compact_10_time_spectral`           |
| Stage 1 | Dataset 2                  | K-Nearest Neighbours | `all_16_signal_features`             |
| Stage 2 | Common faulty training set | HistGradientBoosting | `compact_15_without_stddev_variance` |

Stage 3 does not train a new classifier. It loads the selected Stage 1
model for the relevant dataset version and the selected Stage 2 model,
then evaluates the combined decision path.

### Important interpretation

- Stage 1’s 100% Dataset 2 OOF result is based on only **three
  independent Normal training recordings**. It is not proof of perfect
  Normal detection on future bearings.
- Stage 2’s 87.50% accuracy is measured over **48 faulty training
  recordings** using pooled outer OOF predictions.
- Stage 3 correctly classified 12 of 13 recordings in each supplied test
  version. Dataset 2 has lower balanced accuracy and Macro F1 despite
  having the same overall accuracy as Dataset 1.
- The two supplied test versions share the same underlying faulty test
  recordings. They are not two independent external test cohorts.
- The test files were examined during earlier exploratory work, so Stage
  3 results should be described as performance on the supplied splits,
  not as a completely untouched external benchmark.

For full per-class metrics, confusion matrices, and error analysis, see
the reports in `Documentations/` and the Stage 3 output archive.

------------------------------------------------------------------------

## Dataset

The notebooks work with precomputed window-level feature CSV files. The
EDA report lists the seven files used in the analysis:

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
test. Do not add it as a separate training source.

### Dataset 1 and Dataset 2 are related versions

The two versions are intentionally trained and evaluated separately:

- Both training versions contain the same 48 faulty recordings.
- Both test versions contain the same 12 faulty recordings.
- Their Normal recording allocation differs.
- Dataset 1 uses approximately 50% overlapping windows in both training
  and test.
- Dataset 2 uses approximately 50% overlapping training windows and
  non-overlapping test windows.

Do not concatenate Dataset 1 and Dataset 2 and describe the result as a
larger independent dataset. Doing so would double-count shared faulty
observations.

### Training data used by each stage

**Stage 1 — Binary classifier**

| Dataset   | Class  | Windows | Original recordings |
|-----------|--------|--------:|--------------------:|
| Dataset 1 | Normal |      47 |                   3 |
| Dataset 1 | Faulty |     912 |                  48 |
| Dataset 2 | Normal |      57 |                   3 |
| Dataset 2 | Faulty |     912 |                  48 |

**Stage 2 — Fault-type classifier**

Stage 2 uses only faulty training rows:

| Fault type | Windows | Original recordings |
|------------|--------:|--------------------:|
| Ball       |     228 |                  12 |
| Inner Race |     190 |                  10 |
| Outer Race |     494 |                  26 |
| **Total**  | **912** |              **48** |

### Signal features

The original signal feature set contains:

`RawRMS`, `RMS`, `StdDev`, `Variance`, `Peak`, `PeakToPeak`,
`CrestFactor`, `Kurtosis`, `Skewness`, `MAV`, `DominantFrequency`,
`SpectralCentroid`, `SpectralBandwidth`, `SpectralEntropy`,
`LowBandPower`, `MidBandPower`, and `HighBandPower`.

The notebooks select the required feature columns from the saved model
bundle. Identifiers, labels, fault metadata, window indices, and
operating-condition metadata are not used as model inputs.

**Input requirement:** these models expect the precomputed numerical
features in the same format used for training. The repository tree does
not show a separate raw-waveform inference program that reads a `.mat`
file or a live sensor stream and extracts these features automatically.
Raw vibration signals must first be processed into compatible windows
and features using the same feature definitions and preprocessing as the
training CSVs.

------------------------------------------------------------------------

## Environment setup

The recorded tuned run metadata lists:

- Python `3.13.16`
- scikit-learn `1.6.1`
- XGBoost `3.4.1`

The notebooks also use NumPy, pandas, SciPy, Matplotlib, and Joblib. No
`requirements.txt` appears in the supplied repository tree, so create an
environment manually.

### Local installation

Run these commands from the repository root:

``` bash
python -m venv .venv
```

**Windows PowerShell:**

``` powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

``` bash
source .venv/bin/activate
```

Install the main dependencies:

``` bash
python -m pip install --upgrade pip
python -m pip install numpy pandas scipy matplotlib scikit-learn==1.6.1 xgboost==3.4.1 joblib jupyter
```

The recorded model bundles were produced with scikit-learn 1.6.1. Using
a different scikit-learn or XGBoost version can cause Joblib
compatibility warnings or load-time issues. For reproducible inference,
use compatible versions or retrain and validate the models in the target
environment.

### Open Jupyter

From the repository root:

``` bash
jupyter lab
```

Open the notebooks in the `Notebooks/` directory. Starting Jupyter from
the repository root also makes it easier for the notebooks to locate the
CSV files and output folders.

------------------------------------------------------------------------

## Data placement

The supplied repository tree does not include a `data/` directory.
Create one at the repository root and place the CSV files there:

``` text
CWRU_FaultDetections/
|-- data/
|   |-- cwru_train_1.csv
|   |-- cwru_test_1.csv
|   |-- cwru_train_2.csv
|   |-- cwru_test_2.csv
|   |-- cwru_window_features.csv
|   |-- cwru_file_summary.csv
|   `-- cwru_file_summary_2.csv
|-- Documentations/
|-- Notebooks/
`-- Outputs/
```

For the training notebooks:

- Stage 1 requires `cwru_train_1.csv` and `cwru_train_2.csv`.
- Stage 2 requires `cwru_train_1.csv` and `cwru_train_2.csv`.
- The EDA notebook uses the seven CSVs listed above.
- Stage 3 requires the train/test CSV pairs and the complete Stage 1 and
  Stage 2 tuned model artifacts and matching OOF prediction files.

The notebooks search common locations such as the current working
directory, a `data/` folder, `/mnt/data`, and Kaggle input directories.
Keep the original CSV filenames unchanged.

------------------------------------------------------------------------

## How to run the complete project

Run the notebooks in this order. Use a fresh kernel/session for each
notebook.

### Step 1 — Exploratory data analysis

Open:

``` text
Notebooks/exp-data-analysis.ipynb
```

Make all seven CSV files available, then run all cells from top to
bottom. Review the data-quality checks, class balance, recording split
audit, feature distributions, feature relationships, and generated EDA
report.

The EDA notebook is for understanding and checking the data. It does not
itself produce the Stage 1 or Stage 2 trained classifiers.

### Step 2 — Train and tune Stage 1

Open:

``` text
Notebooks/stage1-with-tunning.ipynb
```

Make these files available:

``` text
cwru_train_1.csv
cwru_train_2.csv
```

Run all cells. The notebook:

1.  Loads Dataset 1 and Dataset 2 separately.
2.  Compares nine classifier families across two feature sets.
3.  Tunes parameters using inner recording-grouped folds.
4.  Evaluates candidates on outer recording-grouped folds.
5.  Selects one final binary classifier for each dataset version.
6.  Saves model bundles, OOF predictions, search histories, fold audits,
    figures, and a ZIP archive.

Expected output folder and archive:

``` text
tuned_stage1_outputs/
tuned_stage1_outputs.zip
```

Important model files:

``` text
tuned_stage1_outputs/models/dataset_1_best_binary_model.joblib
tuned_stage1_outputs/models/dataset_2_best_binary_model.joblib
```

Do not use the old baseline model archive in place of this tuned output.

### Step 3 — Train and tune Stage 2

Open:

``` text
Notebooks/stage2-withtunning.ipynb
```

Make the same two training CSVs available. Run all cells.

The notebook:

1.  Filters to `Class == "Faulty"`.
2.  Verifies the faulty subsets across the two dataset versions.
3.  Compares nine classifier families across two feature sets.
4.  Tunes parameters inside grouped training folds.
5.  Evaluates the candidates using outer recording-grouped folds.
6.  Fits and exports the selected multiclass classifier and its OOF
    predictions.

Expected output folder and archive:

``` text
tuned_stage2_outputs/
tuned_stage2_outputs.zip
```

Important model file:

``` text
tuned_stage2_outputs/models/stage2_best_fault_type_model.joblib
```

### Step 4 — Run the complete hierarchical system

Open:

``` text
Notebooks/stage3-updated.ipynb
```

Make these inputs available:

``` text
cwru_train_1.csv
cwru_test_1.csv
cwru_train_2.csv
cwru_test_2.csv
```

Also attach or extract the **tuned** Stage 1 and Stage 2 output
archives. Stage 3 needs both the selected model bundles and their
matching outer-OOF recording prediction CSVs. A `.joblib` model file by
itself is not enough to reproduce the cross-fitted development
diagnostic.

The Stage 3 artifact locator searches available folders and ZIP archives
for the required model and OOF files. It rejects incomplete baseline
artifacts. The required files are:

**Stage 1**

``` text
models/dataset_1_best_binary_model.joblib
models/dataset_2_best_binary_model.joblib
reports/dataset_1_best_outer_oof_recording_predictions.csv
reports/dataset_2_best_outer_oof_recording_predictions.csv
```

**Stage 2**

``` text
models/stage2_best_fault_type_model.joblib
reports/stage2_best_outer_oof_recording_predictions.csv
```

The notebook then:

1.  Loads the two dataset-specific Stage 1 model bundles.
2.  Loads the common Stage 2 fault-type model.
3.  Verifies feature availability and model metadata.
4.  Joins the selected outer-OOF predictions for development
    diagnostics.
5.  Runs the full cascade on each supplied test split.
6.  Aggregates window predictions into recording-level predictions.
7.  Saves metrics, confusion matrices, error analysis, a Markdown
    report, and a ZIP archive.

Expected output:

``` text
tuned_stage3_outputs/
tuned_stage3_outputs.zip
```

The repository’s `Outputs/stage3_outputs.zip` is a saved Stage 3 results
archive. It is not a substitute for the tuned Stage 1 and Stage 2 model
artifacts.

------------------------------------------------------------------------

## How to use the saved model for new predictions

The saved models can be used outside the training notebooks, provided
that the input is a pandas DataFrame of **precomputed signal-feature
rows** with the same feature definitions used during training.

### 1. Extract the model artifacts

Extract `Outputs/archive.zip` and check that it contains the required
Stage 1 and Stage 2 model files. If it does not, run the tuned Stage 1
and Stage 2 notebooks and use the newly generated
`tuned_stage1_outputs.zip` and `tuned_stage2_outputs.zip`.

For example, after extracting the tuned archives, the model files should
be available under paths equivalent to:

``` text
tuned_stage1_outputs/models/dataset_1_best_binary_model.joblib
tuned_stage1_outputs/models/dataset_2_best_binary_model.joblib
tuned_stage2_outputs/models/stage2_best_fault_type_model.joblib
```

The exact parent folder can differ depending on where the archives are
extracted. The filenames and bundle structure are what matter.

### 2. Load the bundles and predict

The model bundle stores the fitted estimator and its required
feature-column order. Always use `bundle["feature_columns"]` rather than
manually guessing the order.

``` python
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ARTIFACT_ROOT = Path("Outputs/extracted")

def find_unique_file(root, filename):
    matches = list(Path(root).rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {filename} under {root}, found {len(matches)}. "
            "Extract the correct tuned output archive and remove duplicate copies."
        )
    return matches[0]

# Choose Dataset 1 or Dataset 2 to match the Stage 1 model version
dataset_id = 1

stage1_filename = f"dataset_{dataset_id}_best_binary_model.joblib"
stage1_path = find_unique_file(
    ARTIFACT_ROOT, stage1_filename
)
stage2_path = find_unique_file(
    ARTIFACT_ROOT, "stage2_best_fault_type_model.joblib"
)

stage1_bundle = joblib.load(stage1_path)
stage2_bundle = joblib.load(stage2_path)

def predict_from_bundle(bundle, frame):
    feature_columns = bundle["feature_columns"]

    missing = sorted(set(feature_columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required input features: {missing}")

    X = frame.loc[:, feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    if X.isna().any().any() or not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Input features contain missing or infinite values.")

    predictions = bundle["estimator"].predict(X)

    # XGBoost may return encoded class indices; map them back to class labels.
    if bundle.get("model_family") == "XGBoost":
        predictions = np.asarray(bundle["class_order"], dtype=object)[
            np.asarray(predictions, dtype=int)
        ]

    return np.asarray(predictions).astype(str)


def predict_hierarchical_windows(feature_frame, stage1_bundle, stage2_bundle):
    # Return one four-class prediction per input window.
    frame = feature_frame.copy().reset_index(drop=True)

    stage1_prediction = predict_from_bundle(stage1_bundle, frame)

    final_prediction = np.full(len(frame), "Normal", dtype=object)
    faulty_mask = stage1_prediction == "Faulty"

    if faulty_mask.any():
        stage2_prediction = predict_from_bundle(
            stage2_bundle, frame.loc[faulty_mask]
        )
        final_prediction[faulty_mask] = stage2_prediction

    result = pd.DataFrame({
        "stage1_prediction": stage1_prediction,
        "sent_to_stage2": faulty_mask,
        "final_prediction": final_prediction,
    })

    if "File" in frame.columns:
        result.insert(0, "File", frame["File"].astype(str).to_numpy())

    return result


# Example: load a CSV containing new, already-computed feature rows.
new_windows = pd.read_csv("new_bearing_window_features.csv")

window_predictions = predict_hierarchical_windows(
    new_windows,
    stage1_bundle,
    stage2_bundle
)

print(window_predictions.head())
window_predictions.to_csv(
    "new_bearing_window_predictions.csv", index=False
)
```

### 3. Get one prediction per original recording

The model predicts one label per window. If a recording is represented
by multiple windows, the project uses majority voting to produce one
recording-level prediction. Include a `File` column that assigns the
same recording ID to all windows from the same original recording.

``` python
FINAL_CLASS_ORDER = ["Normal", "Ball", "Inner Race", "Outer Race"]

def aggregate_to_recordings(window_predictions):
    if "File" not in window_predictions.columns:
        raise ValueError(
            "A File column is required to aggregate window predictions by recording."
        )

    rows = []

    for file_id, part in window_predictions.groupby("File", sort=True):
        counts = part["final_prediction"].value_counts()
        top_count = counts.max()
        tied_labels = set(counts[counts == top_count].index)

        # Use the same deterministic tie order as the Stage 3 notebook.
        final_label = next(
            label for label in FINAL_CLASS_ORDER if label in tied_labels
        )

        rows.append({
            "File": file_id,
            "prediction": final_label,
            "windows": len(part),
            "stage1_normal_votes": int(
                part["stage1_prediction"].eq("Normal").sum()
            ),
            "stage1_faulty_votes": int(
                part["stage1_prediction"].eq("Faulty").sum()
            ),
            "windows_sent_to_stage2": int(
                part["sent_to_stage2"].sum()
            ),
        })

    return pd.DataFrame(rows)


recording_predictions = aggregate_to_recordings(window_predictions)
print(recording_predictions)
recording_predictions.to_csv(
    "new_bearing_recording_predictions.csv", index=False
)
```

### Choosing Dataset 1 or Dataset 2

The `dataset_id` determines which Stage 1 model is used:

- `dataset_id = 1` loads the Dataset 1 binary classifier.
- `dataset_id = 2` loads the Dataset 2 binary classifier.

Choose the version that matches the feature/window construction used by
the data you are predicting. Stage 2 is the common fault-type model and
is the same for both versions.

### What the prediction labels mean

| Output       | Meaning                                                                     |
|--------------|-----------------------------------------------------------------------------|
| `Normal`     | Stage 1 classified the window as Normal; Stage 2 was not called.            |
| `Ball`       | Stage 1 classified it as Faulty and Stage 2 identified a Ball fault.        |
| `Inner Race` | Stage 1 classified it as Faulty and Stage 2 identified an Inner Race fault. |
| `Outer Race` | Stage 1 classified it as Faulty and Stage 2 identified an Outer Race fault. |

**Inference boundary:** this example starts with a CSV of
already-computed features. It does not read raw `.mat` files, raw
vibration arrays, or a live sensor stream. The feature extraction,
sampling rate, window length, overlap policy, and units must match the
training data before calling the classifiers.

------------------------------------------------------------------------

## Outputs and saved reports

### Stage 1 outputs

The tuned Stage 1 run creates a `tuned_stage1_outputs/` folder and ZIP
archive. Important contents include:

- `models/dataset_1_best_binary_model.joblib`
- `models/dataset_2_best_binary_model.joblib`
- `reports/model_feature_set_ranking.csv`
- `reports/best_configuration_per_model_family.csv`
- `reports/outer_fold_metrics_all_candidates.csv`
- `reports/inner_random_search_history.csv`
- `reports/outer_group_fold_audit.csv`
- Selected outer-OOF window and recording prediction CSVs
- Final full-data search records, run metadata, and confusion-matrix
  figures

### Stage 2 outputs

The tuned Stage 2 run creates a `tuned_stage2_outputs/` folder and ZIP
archive. Important contents include:

- `models/stage2_best_fault_type_model.joblib`
- `reports/model_feature_set_ranking.csv`
- `reports/best_configuration_per_model_family.csv`
- `reports/outer_fold_metrics_all_candidates.csv`
- `reports/inner_random_search_history.csv`
- `reports/outer_group_fold_audit.csv`
- `reports/stage2_best_outer_oof_recording_predictions.csv`
- `reports/stage2_best_outer_oof_window_predictions.csv`
- Final full-data search records, run metadata, and figures

### Stage 3 outputs

The Stage 3 run creates a `tuned_stage3_outputs/` folder and ZIP
archive. Important reports include:

- `reports/hierarchical_test_metrics.csv`
- `reports/hierarchical_outer_oof_metrics.csv`
- Dataset-specific recording-level OOF predictions
- Dataset-specific window- and recording-level test predictions
- `reports/test_recording_error_analysis.csv`
- Confusion-matrix figures
- `reports/CWRU_Tuned_Hierarchical_Final_Report.md`
- `run_manifest.json`

------------------------------------------------------------------------

## Validation methodology

All model selection is based on recording-aware validation, not random
splitting of individual windows.

| Stage   | Outer validation |    Inner search |
|---------|-----------------:|----------------:|
| Stage 1 |  3 grouped folds | 2 grouped folds |
| Stage 2 |  5 grouped folds | 3 grouped folds |

- Group identifier: original recording `File`.
- Primary metric: recording-level Macro F1.
- Supporting metrics: balanced accuracy, class-wise precision/recall,
  and fold variation.
- Window-level predictions are aggregated to recording-level predictions
  using majority vote.
- The saved group-fold audits report zero recording overlap between the
  train and validation groups.

Nested tuning helps keep hyperparameter selection separate from
outer-fold evaluation. However, the winning model family is selected
after comparing candidates, so some model-selection optimism can remain.

------------------------------------------------------------------------

## Limitations

1.  **Limited Normal data:** Each Stage 1 training version has only
    three independent Normal recordings. This is the main limitation for
    Normal-class generalisation and for the complete cascade.
2.  **Fault-class imbalance:** Stage 2 has 12 Ball, 10 Inner Race and 26
    Outer Race training recordings.
3.  **Correlated windows:** The window counts are much larger than the
    number of independent recordings. Grouped validation reduces leakage
    but cannot create additional independent recordings.
4.  **Budgeted hyperparameter search:** Five randomized configurations
    were sampled per model-family/feature-set search. The selected
    settings are the best within that search budget, not a guarantee of
    a global optimum.
5.  **Small supplied test sets:** Each test version contains only 13
    recordings. One incorrect recording changes accuracy by about 7.7
    percentage points.
6.  **Related test versions:** Both test versions contain the same
    underlying faulty test recordings and are not independent
    replications.
7.  **Prior test exploration:** The supplied test files were examined
    during earlier exploratory work. Stage 3 results should be reported
    as supplied-split diagnostics, not an untouched external benchmark.
8.  **Unseen operating conditions:** Generalisation to new bearing
    units, machines, speeds, loads, and acquisition systems has not been
    established.
9.  **Model-selection optimism:** Model families are selected after
    candidate comparisons. A genuinely new external cohort is needed for
    a stronger final estimate.
10. **Model compatibility:** The recorded tuned runs used Python
    3.13.16, scikit-learn 1.6.1, and XGBoost 3.4.1. Use compatible
    versions when loading Joblib files or retrain and revalidate in the
    target environment.
11. **Feature extraction is external to the saved estimator:** the model
    consumes precomputed features. A deployment pipeline still needs a
    validated raw-signal-to-feature step that matches the training
    definitions.

------------------------------------------------------------------------

## Conclusion

The project implements a complete three-stage CWRU bearing-fault
classification workflow. Stage 1 selects a Decision Tree for Dataset 1
and K-Nearest Neighbours for Dataset 2 to separate Normal from Faulty
recordings. Stage 2 selects HistGradientBoosting to identify Ball, Inner
Race, and Outer Race faults. Stage 3 connects these independently
trained classifiers into a four-class diagnostic cascade.

The tuned Stage 1 out-of-fold accuracies are 98.04% for Dataset 1 and
100.00% for Dataset 2. Stage 2 reaches 87.50% recording-level
out-of-fold accuracy with a pooled Macro F1 of 0.8686. The complete
Stage 3 cascade reaches 92.31% recording-level accuracy on each supplied
test version. Dataset 1 has 93.75% balanced accuracy and 0.8810 Macro
F1; Dataset 2 has 75.00% balanced accuracy and 0.7222 Macro F1.

These results show that the hierarchical approach can identify bearing
condition and fault type on the supplied CWRU feature data. They do not
establish deployment-level performance on unseen bearings. The most
valuable next research step is to collect more independent Normal
recordings and evaluate the frozen pipeline on a genuinely new cohort of
bearings and operating conditions.

------------------------------------------------------------------------

## Reproducibility and project artifacts

Keep the three notebooks, their corresponding output archives, and the
documentation together. Stage 3 depends on the exact selected Stage
1/Stage 2 model bundles and matching outer-OOF prediction files. Do not
mix baseline artifacts with tuned artifacts, and do not replace a model
bundle without also using its corresponding feature list and OOF files.
