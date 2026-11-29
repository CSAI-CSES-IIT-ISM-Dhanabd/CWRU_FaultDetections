# CWRU Bearing-Fault Dataset: EDA Findings and Model-Training Plan

**Prepared from:** the executed `CWRU_Professional_EDA` notebook, its pasted execution log, and the supplied `eda_outputs.zip` archive.  
**Report date:** 29 November 2026  
**Scope:** feature-table exploratory analysis and recommendations for the next modelling stage.

---

## 1. Why this analysis was done

Before training a bearing-fault classifier, we need to know what the supplied data actually contains, whether its labels and splits are reliable, and whether any properties of the dataset could make a model look better than it really is.

This report records the findings from the completed EDA and translates them into decisions for model development. It is not a model-performance report: no classifier was fitted in this EDA, and no accuracy or F1 score is claimed here.

The notebook analysed the seven supplied CSV files and exported **24 analysis tables and 24 figures**. All seven inputs were resolved and loaded successfully in the recorded Kaggle run.

## 2. Data included in the analysis

The two train/test pairs are treated as two separate versions of the feature-generation/splitting setup. The complete `cwru_window_features.csv` file is used only to check Dataset 1; it must not be added as another source of training rows.

### 2.1 File inventory

| file                     |   rows |   columns |   unique_files |   unique_record_names |   duplicate_rows |
|:-------------------------|-------:|----------:|---------------:|----------------------:|-----------------:|
| cwru_train_1.csv         |    959 |        30 |             51 |                    51 |                0 |
| cwru_test_1.csv          |    247 |        30 |             13 |                    13 |                0 |
| cwru_train_2.csv         |    969 |        30 |             51 |                    51 |                0 |
| cwru_test_2.csv          |    125 |        30 |             13 |                    13 |                0 |
| cwru_window_features.csv |   1206 |        30 |             64 |                    64 |                0 |
| cwru_file_summary.csv    |     64 |        17 |             64 |                    64 |                0 |
| cwru_file_summary_2.csv  |     64 |        19 |             64 |                    64 |                0 |

The two file-summary tables each contain 64 original recordings. The window-level files contain:

- **Dataset 1:** 959 training windows and 247 test windows (1,206 in total).
- **Dataset 2:** 969 training windows and 125 test windows (1,094 in total).

Both datasets contain 51 training recordings and 13 test recordings. These are the counts of original recordings; window counts should not be treated as independent sample counts.

`cwru_window_features.csv` contains 1,206 rows and matches the concatenation of `cwru_train_1.csv` and `cwru_test_1.csv` exactly, including all columns when row order is ignored. It is therefore a reference copy of Dataset 1, not an additional dataset.

The file-summary counts reconcile exactly with the window files:

| Summary file | Recordings in summary | Observed recordings | Window-count mismatches | Summary windows | Observed windows |
|---|---:|---:|---:|---:|---:|
| `cwru_file_summary.csv` | 64 | 64 | 0 | 1,206 | 1,206 |
| `cwru_file_summary_2.csv` | 64 | 64 | 0 | 1,094 | 1,094 |

The train and test schemas match within Dataset 1 and within Dataset 2, including column order. The two dataset versions have different metadata fields, so they should remain separate experiments.

## 3. Dataset construction and split behaviour

### 3.1 The two versions are related, not independent datasets

The EDA file-level profile shows that the same 48 faulty recordings appear in Dataset 1 training and Dataset 2 training, and the same 12 faulty recordings appear in both test sets. The difference in the normal-recording assignment is:

| Split | Dataset 1 normal recordings | Dataset 2 normal recordings |
|---|---|---|
| Train | `97.mat`, `98.mat`, `99.mat` | `98.mat`, `99.mat`, `100.mat` |
| Test | `100.mat` | `97.mat` |

Thus, the versions are not independent replications. They reuse the same faulty recordings and differ in their window-generation details; one normal recording is moved between train and test. Do not combine Dataset 1 and Dataset 2, and do not describe their test scores as two independent external validations.

### 3.2 Recording-level split audit

| Dataset | Train windows | Test windows | Train recordings | Test recordings | Shared `File` IDs | Shared `RecordName` IDs |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 959 | 247 | 51 | 13 | 0 | 0 |
| 2 | 969 | 125 | 51 | 13 | 0 | 0 |

No original `File` or `RecordName` occurs on both sides of either supplied train/test split. This is a good property: windows from the same original recording have not been divided between the supplied train and test files.

However, windows from one recording are still related to each other. A future random split of window rows for cross-validation would undo this protection and could put highly similar windows from one recording into both training and validation folds. Cross-validation must therefore group by `File`.

### 3.3 Window length and overlap

All reported windows have a median duration of **0.999375 seconds**.

| Dataset | Split | Windows | Median start-time step | Approximate overlap |
|---|---|---:|---:|---:|
| 1 | Train | 959 | 0.5 s | 50% |
| 1 | Test | 247 | 0.5 s | 50% |
| 2 | Train | 969 | 0.5 s | 50% |
| 2 | Test | 125 | 1.0 s | 0% |

The observed start-time spacing agrees with Dataset 2's explicit `OverlapRatio` values: 0.5 in training and 0 in testing. Dataset 1 does not carry that metadata column, but its timestamps show a 0.5-second step in both splits.

This explains much of the difference in the number of test rows. For the 12 faulty test recordings, Dataset 1 has 19 windows per recording (228 total), whereas Dataset 2 has 10 windows per recording (120 total). Dataset 2's test windows are less redundant within each recording because they do not overlap.

**Decision:** choose the dataset version whose test-window policy best matches the intended deployment. Dataset 2 is useful when the intended evaluation should use non-overlapping one-second test segments. Dataset 1 is more representative when the deployed system will use 50%-overlapping windows. State the choice explicitly; do not merge the versions.

![Observed window start-time spacing for Dataset 1](eda_outputs/figures/window_start_spacing_dataset_1.png)

![Observed window start-time spacing for Dataset 2](eda_outputs/figures/window_start_spacing_dataset_2.png)

## 4. Data-quality and label checks

### 4.1 Missing values

The missing-value audit found nulls only in two metadata columns: `FaultType` and `OuterRacePos`.

| input_file           | column       |   missing_count |   missing_percent |
|:---------------------|:-------------|----------------:|------------------:|
| cwru_train_1         | FaultType    |              47 |              4.90 |
| cwru_train_1         | OuterRacePos |             465 |             48.49 |
| cwru_test_1          | FaultType    |              19 |              7.69 |
| cwru_test_1          | OuterRacePos |             209 |             84.62 |
| cwru_train_2         | FaultType    |              57 |              5.88 |
| cwru_train_2         | OuterRacePos |             475 |             49.02 |
| cwru_test_2          | FaultType    |               5 |              4.00 |
| cwru_test_2          | OuterRacePos |             105 |             84.00 |
| cwru_window_features | FaultType    |              66 |              5.47 |
| cwru_window_features | OuterRacePos |             674 |             55.89 |
| cwru_file_summary    | FaultType    |               4 |              6.25 |
| cwru_file_summary    | OuterRacePos |              36 |             56.25 |
| cwru_file_summary_2  | FaultType    |               4 |              6.25 |
| cwru_file_summary_2  | OuterRacePos |              36 |             56.25 |

These missing values are structurally expected:

- `FaultType` is null for Normal recordings because there is no fault subtype to assign.
- `OuterRacePos` is applicable to Outer Race defects; it is null for Normal, Ball and Inner Race records.

The label-integrity audit confirms that there are **zero** Normal rows with a non-null `FaultType`, **zero** Faulty rows with a null `FaultType`, and zero invalid class or subtype labels in all four train/test files. The metadata-consistency audit also reports zero recordings with conflicting values for the checked metadata fields.

No missing values were reported in the 17 selected numerical signal features. Therefore, the current evidence does not indicate a need to impute the baseline model inputs. Do not fill the missing `FaultType` values with an arbitrary number or treat the expected nulls as corrupt rows. For Stage 2, filter to `Class == "Faulty"`; those rows have valid subtype labels.

### 4.2 Duplicates, non-finite values and feature validity

- Exact duplicate rows: **0 in all seven CSVs**.
- Positive/negative infinite values: **0 in all seven CSVs**.
- All 17 selected signal features exist and are numeric in each of the four model-development files.
- The train/test column schemas match within each dataset.
- The metadata consistency table reports no within-recording conflicts.

**Decision:** retain the supplied rows. There is no evidence here to justify dropping rows for duplicates, invalid labels, missing signal features or infinite values.

## 5. Class balance and label structure

### 5.1 Binary target: Normal vs Faulty

|   dataset | split   | Class   |   windows |   share_percent |
|----------:|:--------|:--------|----------:|----------------:|
|         1 | train   | Faulty  |       912 |           95.10 |
|         1 | train   | Normal  |        47 |            4.90 |
|         1 | test    | Faulty  |       228 |           92.31 |
|         1 | test    | Normal  |        19 |            7.69 |
|         2 | train   | Faulty  |       912 |           94.12 |
|         2 | train   | Normal  |        57 |            5.88 |
|         2 | test    | Faulty  |       120 |           96.00 |
|         2 | test    | Normal  |         5 |            4.00 |

At the original-recording level, the imbalance is more important than the window counts:

|   dataset | split   | Class   |   recordings |
|----------:|:--------|:--------|-------------:|
|         1 | test    | Faulty  |           12 |
|         1 | test    | Normal  |            1 |
|         1 | train   | Faulty  |           48 |
|         1 | train   | Normal  |            3 |
|         2 | test    | Faulty  |           12 |
|         2 | test    | Normal  |            1 |
|         2 | train   | Faulty  |           48 |
|         2 | train   | Normal  |            3 |

Each training split has 48 Faulty recordings and only 3 Normal recordings. Each test split has 12 Faulty recordings and only 1 Normal recording. The window-level training ratio is approximately **19.4:1** in Dataset 1 and **16:1** in Dataset 2.

An always-Faulty classifier would already obtain 95.1% training accuracy on Dataset 1 and 94.1% on Dataset 2. Those numbers would not mean that it has learnt to recognise Normal bearings. Accuracy alone is therefore not an adequate model-selection metric.

**Decision:** begin with class-weighted models and report balanced accuracy, macro-F1, per-class precision/recall and a confusion matrix. Keep the class-wise results visible, especially the Normal recall/specificity. Do not use random oversampling across the complete dataset. If resampling is tested, it must happen only inside each training fold; given the very small number of independent Normal recordings, class weighting is the safer first experiment.

### 5.2 Fault subtype target

Among Faulty training windows, the observed subtype counts are:

| Subtype | Training windows | Share of faulty training windows | Training recordings |
|---|---:|---:|---:|
| Outer Race | 494 | 54.17% | 26 |
| Ball | 228 | 25.00% | 12 |
| Inner Race | 190 | 20.83% | 10 |

The test composition is different:

| Subtype | Dataset 1 test windows | Dataset 2 test windows | Test recordings |
|---|---:|---:|---:|
| Ball | 76 | 40 | 4 |
| Inner Race | 114 | 60 | 6 |
| Outer Race | 38 | 20 | 2 |

The model sees substantially more Outer Race examples in training, while Inner Race forms half of the faulty test windows. This is a real difference in subtype composition, not just a difference in total test-row count.

**Decision:** for a fault-subtype classifier, use class-aware metrics such as macro-F1, balanced accuracy and recall for each subtype. Do not rely on micro accuracy alone.

## 6. Recording-level operating conditions and a potential shortcut

The file-summary metadata contains 64 recordings:

- 60 Faulty and 4 Normal.
- 28 Outer Race, 16 Inner Race and 16 Ball recordings; the four Normal recordings have no fault subtype.
- `Load_HP` values 0, 1, 2 and 3 each occur in 16 recordings.
- `Speed_RPM` values 1797, 1772, 1750 and 1730 each occur in 16 recordings.
- `Original_Fs` is 12,000 Hz for 60 recordings and 48,000 Hz for 4 recordings.
- `Target_Fs` is 1,600 Hz for all 64 recordings.

The original sampling frequency is therefore strongly associated with the class in this supplied set: the 60 Faulty recordings use 12 kHz and the four Normal recordings use 48 kHz. A model given `Original_Fs` could exploit this dataset-specific association rather than learn only bearing-condition information.


The cross-tabulation confirms the association directly:

| Class | Original sampling rate 12,000 Hz | Original sampling rate 48,000 Hz |
|---|---:|---:|
| Faulty | 60 | 0 |
| Normal | 0 | 4 |

This is a dataset-specific shortcut risk, not a reason to change the labels. It is a reason to keep sampling-rate metadata out of the signal-only baseline.

**Decision:** exclude `Original_Fs` and `Target_Fs` from the initial feature matrix. Keep `Load_HP` and `Speed_RPM` out of the first signal-only baseline as well, then test them in a separately named experiment if these operating conditions will be available at prediction time. This lets us measure whether they add useful information without confusing the result with the signal-only baseline.

![Recording window coverage](eda_outputs/figures/recording_window_coverage.png)

## 7. What the signal features show

The initial feature set contains 17 numerical signal-derived features:

`RawRMS`, `RMS`, `StdDev`, `Variance`, `Peak`, `PeakToPeak`, `CrestFactor`, `Kurtosis`, `Skewness`, `MAV`, `DominantFrequency`, `SpectralCentroid`, `SpectralBandwidth`, `SpectralEntropy`, `LowBandPower`, `MidBandPower`, and `HighBandPower`.

No feature was constant or had three or fewer unique values in either training set. `DominantFrequency` has 59 distinct values; the other features have hundreds of distinct values. The current checks do not identify a feature that should be removed simply because it is constant.

### 7.1 Normal vs Faulty

The boxplots show that several amplitude-related features (including RMS-like measures, Peak, PeakToPeak and MAV) generally have higher medians and wider ranges for Faulty windows. CrestFactor and Kurtosis also show broader Faulty distributions. SpectralCentroid and SpectralEntropy show noticeable differences between the two classes in the displayed training data.

There is still within-class spread and some overlap. These plots suggest candidate predictors; they do not prove that one feature will classify unseen recordings correctly. The Normal boxplots are based on only three training recordings, even though those recordings contribute multiple windows.

![Dataset 1 features by binary class](eda_outputs/figures/features_by_class_dataset_1.png)

![Dataset 2 features by binary class](eda_outputs/figures/features_by_class_dataset_2.png)

### 7.2 Differences between fault subtypes

The fault-subtype boxplots show differences in the distributions of some amplitude and spectral features across Ball, Inner Race and Outer Race. There is also visible overlap between subtype distributions. That means subtype prediction should be treated as a multivariate classification problem and assessed on held-out recordings, rather than selecting a single feature from its plot.

![Dataset 1 features by fault subtype](eda_outputs/figures/features_by_fault_type_dataset_1.png)

![Dataset 2 features by fault subtype](eda_outputs/figures/features_by_fault_type_dataset_2.png)

### 7.3 Feature scales and skew

The training descriptive statistics show that the features are on very different numerical scales. For example, RMS is around 0.08 on average, SpectralCentroid is around 522, and the band-power features are much smaller (LowBandPower around 0.00005 and HighBandPower around 0.0118 in Dataset 1 training).

The histograms also show long-tailed or skewed distributions for several magnitude and power features. This matters for models whose optimisation depends on feature scale.


The following table gives the training-set mean, standard deviation and median for each feature. These are descriptive summaries, not feature-selection scores.

**Dataset 1 training windows**

| feature           |       mean |        std |        50% |
|:------------------|-----------:|-----------:|-----------:|
| RawRMS            |   0.081845 |   0.084963 |   0.047684 |
| RMS               |   0.080295 |   0.085281 |   0.045697 |
| StdDev            |   0.080295 |   0.085281 |   0.045697 |
| Variance          |   0.013713 |   0.039053 |   0.002088 |
| Peak              |   0.316241 |   0.280830 |   0.174549 |
| PeakToPeak        |   0.600715 |   0.541076 |   0.323352 |
| CrestFactor       |   3.980554 |   0.802011 |   3.820324 |
| Kurtosis          |   3.814364 |   1.380417 |   3.201010 |
| Skewness          |   0.082974 |   0.105096 |   0.067620 |
| MAV               |   0.062053 |   0.069828 |   0.036591 |
| DominantFrequency | 555.748697 | 163.718948 | 594.000000 |
| SpectralCentroid  | 522.095357 |  53.669546 | 522.612403 |
| SpectralBandwidth | 145.665778 |  48.146902 | 153.710478 |
| SpectralEntropy   |   0.607747 |   0.092984 |   0.612397 |
| LowBandPower      |   0.000050 |   0.000202 |   0.000001 |
| MidBandPower      |   0.000188 |   0.000082 |   0.000159 |
| HighBandPower     |   0.011840 |   0.033777 |   0.001533 |

**Dataset 2 training windows**

| feature           |       mean |        std |        50% |
|:------------------|-----------:|-----------:|-----------:|
| RawRMS            |   0.081394 |   0.084637 |   0.047080 |
| RMS               |   0.079839 |   0.084956 |   0.045549 |
| StdDev            |   0.079839 |   0.084956 |   0.045549 |
| Variance          |   0.013584 |   0.038871 |   0.002075 |
| Peak              |   0.314170 |   0.280113 |   0.172744 |
| PeakToPeak        |   0.596688 |   0.539718 |   0.319896 |
| CrestFactor       |   3.972117 |   0.801649 |   3.803489 |
| Kurtosis          |   3.801884 |   1.378305 |   3.190332 |
| Skewness          |   0.085091 |   0.104632 |   0.070687 |
| MAV               |   0.061715 |   0.069545 |   0.036377 |
| DominantFrequency | 553.113519 | 164.235964 | 594.000000 |
| SpectralCentroid  | 521.035216 |  54.144041 | 522.099509 |
| SpectralBandwidth | 145.738400 |  47.886610 | 154.311555 |
| SpectralEntropy   |   0.606563 |   0.092707 |   0.607640 |
| LowBandPower      |   0.000049 |   0.000201 |   0.000001 |
| MidBandPower      |   0.000187 |   0.000082 |   0.000158 |
| HighBandPower     |   0.011728 |   0.033619 |   0.001475 |

The full minimum, quartiles and maximum values are retained in `tables/feature_descriptive_statistics.csv`.

**Decision:** use a preprocessing `Pipeline`. For Logistic Regression, SVM or other scale-sensitive models, compare `StandardScaler` with `RobustScaler`, fitting the scaler separately inside each training fold. Tree models such as Random Forest or Extra Trees do not require standardisation, so keep their raw-feature baseline as a comparison. Do not fit a scaler once on the full train-plus-test data.

### 7.4 Strongly correlated features

The largest Spearman correlations are similar in both datasets:

|   dataset | feature_1   | feature_2   |   spearman_correlation |
|----------:|:------------|:------------|-----------------------:|
|         1 | RMS         | StdDev      |                 1.0000 |
|         1 | RMS         | Variance    |                 1.0000 |
|         1 | StdDev      | Variance    |                 1.0000 |
|         1 | RMS         | MAV         |                 0.9977 |
|         1 | StdDev      | MAV         |                 0.9977 |
|         1 | Variance    | MAV         |                 0.9977 |
|         1 | Peak        | PeakToPeak  |                 0.9959 |
|         1 | RawRMS      | RMS         |                 0.9887 |
|         1 | RawRMS      | StdDev      |                 0.9887 |
|         1 | RawRMS      | Variance    |                 0.9887 |
|         1 | RawRMS      | MAV         |                 0.9848 |
|         1 | RMS         | PeakToPeak  |                 0.9762 |
|         2 | RMS         | StdDev      |                 1.0000 |
|         2 | RMS         | Variance    |                 1.0000 |
|         2 | StdDev      | Variance    |                 1.0000 |
|         2 | RMS         | MAV         |                 0.9978 |
|         2 | StdDev      | MAV         |                 0.9978 |
|         2 | Variance    | MAV         |                 0.9978 |
|         2 | Peak        | PeakToPeak  |                 0.9958 |
|         2 | RawRMS      | RMS         |                 0.9892 |
|         2 | RawRMS      | StdDev      |                 0.9892 |
|         2 | RawRMS      | Variance    |                 0.9892 |
|         2 | RawRMS      | MAV         |                 0.9855 |
|         2 | RMS         | PeakToPeak  |                 0.9762 |

The most notable relationships are:

- `RMS`, `StdDev` and `Variance` have Spearman correlation **1.0000** with one another.
- `RMS` and `MAV` are around **0.9977**.
- `Peak` and `PeakToPeak` are around **0.9959**.
- `RawRMS` and `RMS` are around **0.9887**.
- `CrestFactor` and `Kurtosis` are around **0.892**.
- `SpectralBandwidth` and `HighBandPower` have a strong negative correlation (around **-0.804**).

Spearman correlation of 1.0 means the values have a perfectly monotonic rank relationship in these training windows; it does not, by itself, prove the columns are numerically identical. Check the feature definitions and exact values before removing any column.

**Decision:** retain all 17 features for the first baseline so the reference experiment is clear. Then run documented ablations—for example, keep one of `RMS`/`StdDev`/`Variance` at a time and compare validation performance. Test the `Peak`/`PeakToPeak` pair in the same way. Feature removal should be based on grouped validation results, not correlation alone.

![Dataset 1 Spearman correlation](eda_outputs/figures/spearman_correlation_dataset_1.png)

![Dataset 2 Spearman correlation](eda_outputs/figures/spearman_correlation_dataset_2.png)

## 8. Train–test distribution differences

The notebook compared training and test distributions using the Kolmogorov–Smirnov statistic (KS) and standardised mean difference (SMD). It also repeated the comparison on Faulty windows only. The Faulty-only comparison is useful because it checks whether the shift is still present after removing the Normal class from the comparison.

The strongest Faulty-only differences are:

|   dataset | feature           |   train_mean |   test_mean |   KS_statistic |   SMD_train_minus_test |   absolute_SMD |
|----------:|:------------------|-------------:|------------:|---------------:|-----------------------:|---------------:|
|         1 | CrestFactor       |       4.0116 |      3.2924 |         0.4123 |                 1.1075 |         1.1075 |
|         1 | Kurtosis          |       3.8659 |      2.7841 |         0.4507 |                 1.0478 |         1.0478 |
|         1 | SpectralEntropy   |       0.6109 |      0.5161 |         0.4309 |                 0.8935 |         0.8935 |
|         1 | LowBandPower      |       0.0001 |      0.0000 |         0.2248 |                 0.3442 |         0.3442 |
|         1 | SpectralBandwidth |     146.1280 |    132.1690 |         0.1831 |                 0.2967 |         0.2967 |
|         1 | Variance          |       0.0144 |      0.0260 |         0.1338 |                -0.2401 |         0.2401 |
|         2 | CrestFactor       |       4.0116 |      3.2873 |         0.4140 |                 1.1121 |         1.1121 |
|         2 | Kurtosis          |       3.8659 |      2.7868 |         0.4531 |                 1.0442 |         1.0442 |
|         2 | SpectralEntropy   |       0.6109 |      0.5166 |         0.4447 |                 0.8943 |         0.8943 |
|         2 | LowBandPower      |       0.0001 |      0.0000 |         0.2329 |                 0.3453 |         0.3453 |
|         2 | SpectralBandwidth |     146.1280 |    132.2952 |         0.1831 |                 0.2952 |         0.2952 |
|         2 | Variance          |       0.0144 |      0.0260 |         0.1338 |                -0.2403 |         0.2403 |

For both dataset versions, the largest differences are consistently in:

- `Kurtosis` (KS around 0.451–0.453; absolute SMD around 1.04).
- `CrestFactor` (KS around 0.412–0.414; absolute SMD around 1.11).
- `SpectralEntropy` (KS around 0.431–0.445; absolute SMD around 0.89).

For these features, the training means are higher than the test means in the Faulty-only comparison. The differences remain after restricting the analysis to Faulty windows, so the shift cannot be explained only by the different proportions of Normal and Faulty rows. The subtype composition also differs, so this should be investigated further within each subtype and by original recording.

The KS p-values are exported for reference, but they should **not** be treated as formal independent-sample significance tests here. Windows from the same original file are related, and overlapping windows are especially dependent. The KS statistic and SMD are being used as descriptive diagnostics, not as proof of a population-level difference.

**Decision:** investigate the shift before drawing conclusions from test performance. Compare the three fault types separately, inspect per-recording feature distributions, and examine Load/RPM conditions. Do not "correct" the test distribution by fitting transformations on test data. Any scaler or transform must be fitted on the training portion of each fold.

![Dataset 1 train/test feature shift](eda_outputs/figures/train_test_feature_shift_dataset_1.png)

![Dataset 2 train/test feature shift](eda_outputs/figures/train_test_feature_shift_dataset_2.png)

## 9. Outlier screening

The notebook applies the IQR rule to the **training split only**. A value is flagged when it falls below `Q1 - 1.5 × IQR` or above `Q3 + 1.5 × IQR`.

The features with the largest flagged proportions are:

|   dataset | feature       |   flagged_windows |   flagged_percent |   lower_IQR_fence |   upper_IQR_fence |
|----------:|:--------------|------------------:|------------------:|------------------:|------------------:|
|         1 | HighBandPower |               178 |           18.5610 |           -0.0073 |            0.0142 |
|         1 | Variance      |               170 |           17.7268 |           -0.0076 |            0.0154 |
|         1 | LowBandPower  |               145 |           15.1199 |           -0.0000 |            0.0000 |
|         1 | RMS           |               114 |           11.8874 |           -0.0428 |            0.1574 |
|         1 | StdDev        |               114 |           11.8874 |           -0.0428 |            0.1574 |
|         1 | MAV           |               114 |           11.8874 |           -0.0301 |            0.1185 |
|         1 | RawRMS        |               112 |           11.6788 |           -0.0462 |            0.1658 |
|         1 | Kurtosis      |                91 |            9.4891 |            0.7860 |            6.3576 |
|         2 | HighBandPower |               179 |           18.4727 |           -0.0072 |            0.0141 |
|         2 | Variance      |               174 |           17.9567 |           -0.0074 |            0.0152 |
|         2 | LowBandPower  |               147 |           15.1703 |           -0.0000 |            0.0000 |
|         2 | RawRMS        |               114 |           11.7647 |           -0.0418 |            0.1626 |
|         2 | RMS           |               114 |           11.7647 |           -0.0416 |            0.1560 |
|         2 | StdDev        |               114 |           11.7647 |           -0.0416 |            0.1560 |
|         2 | MAV           |               114 |           11.7647 |           -0.0287 |            0.1171 |
|         2 | Kurtosis      |                93 |            9.5975 |            0.7778 |            6.3336 |

The highest flagged proportions are in `HighBandPower` (about 18.5%), `Variance` (about 17.7–18.0%) and `LowBandPower` (about 15.1–15.2%). RMS, StdDev and MAV each have roughly 11.8% flagged rows. Some features naturally have skewed distributions, so IQR flags do not automatically mean measurement errors.

**Decision:** no rows or values were removed, clipped or replaced during EDA. Keep the original values for the first baseline. As a controlled experiment, compare the baseline with a `RobustScaler`; if clipping/winsorisation is later tested, learn the clipping limits using only the current training fold and apply those same limits to its validation fold. Never calculate limits using the complete dataset or the final test set.

## 10. Recommended model formulation

The labels support two related tasks. A practical first design is a two-stage model:

### Stage 1 — binary condition detection

- **Target:** `Class` (`Normal` or `Faulty`).
- **Inputs:** the 17 signal features listed in Section 7.
- **Training data:** one selected dataset's training file only.
- **Validation:** recording-grouped cross-validation using `File` as the group.
- **First models:** a majority-class `DummyClassifier` as a sanity baseline, followed by class-weighted Logistic Regression and a tree ensemble (Random Forest or Extra Trees).
- **Main metrics:** balanced accuracy, macro-F1, per-class precision and recall, confusion matrix. Also report Faulty recall and Normal recall/specificity explicitly.

The reason for including the dummy baseline is important: because around 94–95% of training windows are Faulty, a model that always predicts Faulty can achieve high accuracy while failing to identify Normal recordings.

### Stage 2 — fault subtype identification

- **Rows:** only those with `Class == "Faulty"`.
- **Target:** `FaultType` (`Ball`, `Inner Race`, `Outer Race`).
- **Inputs:** the same 17 signal features initially.
- **Validation:** grouped by original `File`; never split windows from one file across folds.
- **Main metrics:** macro-F1, balanced accuracy, per-subtype recall and confusion matrix.

An alternative is a single four-class target (`Normal`, `Ball`, `Inner Race`, `Outer Race`). If that is tested, create a separate derived target from `Class` and `FaultType`; do not overwrite the original labels. Compare the four-class model with the two-stage system using the same recording-wise validation logic.

## 11. Validation design and leakage prevention

### 11.1 Group by original recording

For Stage 1, there are only three Normal training recordings. A sensible starting point is **3-fold `StratifiedGroupKFold`**, with `groups=File`, followed by an explicit check that every validation fold contains a Normal recording and every class is represented. The small number of Normal groups means the result will have high variability; report fold-level scores, not just the mean.

For Stage 2, there are 48 Faulty training recordings (12 Ball, 10 Inner Race and 26 Outer Race). A 3- or 5-fold `StratifiedGroupKFold` can be tested, again checking that every fold contains each subtype. If a fold lacks a subtype, change the fold count rather than silently reporting an incomplete metric.

Random `train_test_split` or ordinary `KFold` on window rows is not appropriate for this data.

### 11.2 Use a pipeline

All learned preprocessing must be fitted inside each cross-validation training fold:

1. Select the 17 signal columns.
2. Apply the chosen scaler or transformation, if required by the model.
3. Fit the classifier.
4. Predict the held-out recording groups.
5. Store out-of-fold predictions and calculate the metrics.

Class weights are calculated from the current training fold. If sampling is tested later, it must also occur inside the fold and never before the grouped split.

### 11.3 Report both window-level and recording-level results

The model is trained on windows, but windows from one original signal are not independent. Report window-level metrics for comparability, and also aggregate per-window probabilities for each `File` (for example, mean probability or majority vote) to produce a recording-level prediction. The recording-level result is especially important for the Normal class, but it will be imprecise because each supplied test set contains only one Normal recording.

## 12. Model-training feature policy

| Column group | Initial treatment | Reason |
|---|---|---|
| 17 signal-derived features | Include | These are the intended baseline predictors. |
| `Class` | Target in Stage 1, never an input | Binary label. |
| `FaultType` | Target in Stage 2, never an input | Fault subtype label; null for Normal by design. |
| `File`, `RecordName` | Keep for grouping/audit only | Identifiers can encode source or fault identity. |
| `FaultDiameter_in`, `OuterRacePos` | Exclude from baseline | Fault descriptors; may reveal target information and may not be known at inference. |
| `Window`, `StartTime`, `EndTime` | Exclude | Window position/time metadata, not signal measurements. |
| `Split`, `OverlapRatio` | Exclude | Dataset construction metadata. |
| `Original_Fs`, `Target_Fs` | Exclude | Sampling metadata; Original_Fs is strongly associated with class in the supplied summaries. |
| `Load_HP`, `Speed_RPM` | Optional separate experiment | Operating conditions; use only if known at inference and explicitly documented. |

The initial feature matrix should therefore contain **only the 17 selected signal features**, with the target kept in a separate variable and `File` retained separately for grouped validation.

## 13. Practical order of experiments

The following order keeps the experiments interpretable and avoids changing several things at once.

| Order | Experiment | What it answers |
|---:|---|---|
| 1 | Majority-class dummy baseline | How misleading would accuracy be without learning? |
| 2 | Full 17-feature Logistic Regression with class weights and fold-fitted scaling | A simple, interpretable baseline. |
| 3 | Random Forest / Extra Trees with class weights | Whether nonlinear feature interactions improve results. |
| 4 | StandardScaler vs RobustScaler for scale-sensitive models | Whether extreme values and scale differences affect performance. |
| 5 | Feature ablation for the RMS/StdDev/Variance group and Peak/PeakToPeak pair | Whether redundant features can be removed without loss. |
| 6 | Signal-only vs signal + Load/Speed | Whether operating conditions add useful information when available at inference. |
| 7 | Stage 2 subtype classifier on Faulty recordings | How well the model distinguishes Ball, Inner Race and Outer Race. |
| 8 | Recording-level aggregation | Whether window predictions combine into reliable recording decisions. |

Keep a results table for every run: dataset version, target, feature set, model, class-weight setting, scaler, grouped-CV fold scores, macro-F1, balanced accuracy, per-class recall and notes. This will make the eventual model choice traceable to evidence rather than intuition.

## 14. Important evaluation caveat

The EDA has already inspected the supplied test sets' labels, class composition and feature distributions. That is useful for documenting the dataset, but from this point onward the test files should be locked: do not use their metrics to select features, thresholds, scalers or hyperparameters.

If decisions are changed specifically because of what was observed in these test distributions, the supplied test sets should be described as part of exploratory development rather than as a completely blind final evaluation. For a strong final claim, use a new independent recording-level holdout or external data after all design choices are frozen.

Also remember that Dataset 1 and Dataset 2 reuse the same underlying faulty recordings. Testing on both does not provide two independent confirmations.

## 15. What this EDA has and has not done

**Completed in EDA**

- Loaded and inventoried all seven CSV files.
- Checked schema, required features, labels, missing values, duplicates and non-finite values.
- Checked metadata consistency and summary-file reconciliation.
- Verified recording-level train/test separation.
- Measured window duration, start-time spacing and overlap.
- Examined class and fault-subtype balance at window and recording level.
- Reviewed feature distributions, correlations, outliers and train/test shifts.
- Exported the analysis tables and figures.

**Not performed in EDA**

- No outlier rows were deleted or clipped.
- No missing signal features were imputed.
- No SMOTE or other resampling was applied.
- No scaler or feature transformation was fitted for a model.
- No features were removed from the supplied CSVs.
- No machine-learning classifier was trained or evaluated.
- No raw `.mat` waveform or envelope-spectrum analysis was performed; this notebook analyses the supplied window-level feature CSVs.

---

## 16. Overall conclusion

The supplied feature tables are structurally consistent: the expected signal columns are present, there are no exact duplicate rows or infinite values, labels pass the integrity checks, and the recording-level train/test splits have no shared file identifiers. The file summaries also reconcile with the observed window counts.

The main issues for modelling are not basic CSV corruption. They are the severe shortage of independent Normal recordings, the changed fault-subtype mix between train and test, the different window-overlap policies, and the noticeable train/test distribution differences in features such as Kurtosis, CrestFactor and SpectralEntropy. Several features are also strongly correlated, while IQR screening flags a substantial number of high values in some power and amplitude features.

For that reason, the first model should use the 17 signal features without deleting outliers, use class weights rather than immediate aggressive resampling, and be validated by original recording (`File`) rather than by randomly splitting windows. Feature removal, scaling choices and any outlier treatment should be compared through grouped cross-validation. The supplied test split should be used only after those decisions have been frozen.

The key point is that the modelling plan now follows the evidence found in EDA: we know what to keep, what to exclude, what to investigate further and what limitations must be reported.

---

## Appendix A — exported tables

The complete CSV tables are in `eda_outputs/tables/` inside the supplied output ZIP:

- `binary_class_recording_counts.csv`
- `binary_class_window_counts.csv`
- `constant_feature_report.csv`
- `dataset_inventory.csv`
- `duplicate_rows.csv`
- `fault_type_window_counts.csv`
- `feature_correlations.csv`
- `feature_descriptive_statistics.csv`
- `feature_validation.csv`
- `file_level_profile.csv`
- `iqr_outlier_screening.csv`
- `label_integrity.csv`
- `leakage_column_review.csv`
- `metadata_consistency.csv`
- `missing_values.csv`
- `nonfinite_values.csv`
- `recording_metadata_profile.csv`
- `schema_comparison.csv`
- `spearman_correlation_matrix_dataset_1.csv`
- `spearman_correlation_matrix_dataset_2.csv`
- `split_leakage_audit.csv`
- `summary_reconciliation.csv`
- `train_test_feature_shift.csv`
- `window_spacing.csv`

## Appendix B — exported figures

The figures are in `eda_outputs/figures/` inside the ZIP. The key figures are embedded above; the complete archive contains:

- `binary_class_distribution.png`
- `fault_type_distribution.png`
- `feature_histograms_dataset_1.png`
- `feature_histograms_dataset_2.png`
- `features_by_class_dataset_1.png`
- `features_by_class_dataset_2.png`
- `features_by_fault_type_dataset_1.png`
- `features_by_fault_type_dataset_2.png`
- `missingness_cwru_file_summary.png`
- `missingness_cwru_file_summary_2.png`
- `missingness_cwru_test_1.png`
- `missingness_cwru_test_2.png`
- `missingness_cwru_train_1.png`
- `missingness_cwru_train_2.png`
- `missingness_cwru_window_features.png`
- `recording_window_coverage.png`
- `spearman_correlation_dataset_1.png`
- `spearman_correlation_dataset_2.png`
- `train_test_feature_shift_dataset_1.png`
- `train_test_feature_shift_dataset_2.png`
- `window_start_spacing_dataset_1.png`
- `window_start_spacing_dataset_2.png`
- `windows_per_recording_dataset_1.png`
- `windows_per_recording_dataset_2.png`

## Appendix C — run environment

The execution log records Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, Matplotlib 3.10.0 and Seaborn 0.13.2. The seven CSV paths resolved from the Kaggle input dataset `shubhamindia/cwru-datasets`.
