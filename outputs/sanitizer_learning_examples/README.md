# Sanitizer Learning Examples

These are **synthetic numerical teaching examples**, not actual EMBER samples or paper results. The numbers are small, but the scores and decisions are computed with the project's actual sanitizer functions. Open `00_file_guide.csv`, then follow the numbered files in Excel.

## What the detector sees

All 40 rows have training label 0 (benign), including four invented poisoned examples. The detector receives ONLY scaled f1/f2. `is_poisoned_EVALUATION_ONLY` and `teaching_group_NOT_INPUT` never enter model fitting. The lesson begins after feature selection: f1/f2 stand in for preselected coordinates, not a SHAP matrix. Forty hypothetical malware rows explain `total_train_rows=80`; those rows are not part of this detector lesson.

Use the same sample_id across files. B01 is ordinary clean data, B31 is from a rare but clean group, and P01 is an invented poisoned row. A row can be suspicious without being poisoned.

## 1. Preprocessing

For each feature: scaled = -1 + 2*(value-min)/(max-min). This matches our sanitizer's MinMax scaling, NOT StandardScaler. File 03 supplies the exact min/max. File 02 is the actual detector input.

## 2. Isolation Forest

Random trees split feature values. Samples requiring shorter isolation paths tend to have higher anomaly scores. File 05 shows real decisions from one fitted tree; the forest uses 100 trees. File 04 gives the mean path with a correction when a leaf contains multiple rows. The actual score is 2^(-mean_adjusted_path / c(max_samples)); larger means more suspicious. The saved score_threshold is -model.offset_. Predict -1 means remove. Contamination is a decision-budget setting, not knowledge of which rows are poisoned. Our reconstructed scores were numerically checked against sklearn's actual score_samples.

## 3. Spectral Signature

Subtract the feature means, find the leading right-singular vector of the centered matrix, and project each row onto that direction. suspicious score = (f1_centered*direction_f1 + f2_centered*direction_f2)^2. File 06 exposes each term. Remove the largest 10% of scores (four rows in this lesson). Direction sign is arbitrary: squaring makes +v and -v equivalent. The scores are not probabilities. There is no oracle poison-count removal here.

## 4. Our HDBSCAN defense

This is more than generic HDBSCAN outlier detection. The project clusters the scaled features, computes per-cluster average silhouettes, applies a cluster-size threshold, normalizes the resulting cluster statistic, and assigns keep probabilities. Do NOT read cluster IDs as risk rankings: IDs are arbitrary.

Here: min_cluster_size=3, min_samples=2, full-training count=80, and max cluster size=ceil(10%*80)=8. For clusters larger than 8 the size-adjusted silhouette is -1. For smaller clusters it is the mean silhouette. Normalize those values over the rows to [0,1]. Then keep_probability = clip(1 - normalized_silhouette + 0.2, 0, 1); suspicious score = 1 - keep_probability. A seeded uniform random draw decides removal: remove when draw > keep_probability. File 07 contains every term. A keep probability of 0.2 means an 80% removal probability, not a guaranteed removal. This example uses the primary silhouette branch; the production code has a fallback when silhouettes cannot be computed.

## 5. Evaluation comes last

Recall = removed poisoned / total poisoned. Precision = removed poisoned / all removed. Clean false-positive rate = removed clean / total clean. File 09 calculates these only after scoring/removal. No classifier retraining or ASR evaluation occurs in this lesson. Changing the evaluation-only poison labels does not change the HDBSCAN removal mask; that was explicitly checked.

## Settings differ from the paper on purpose

The tiny lesson uses IF contamination=10%, spectral removal=10%, and absolute HDBSCAN parameters 3/2 so there is enough structure to inspect. The paper setting used 2% contamination/removal and different cluster sizes derived from the real dataset. Toy results cannot be used as experimental evidence or a claim that one defense is superior.

## Reproduce

From the project root: `python3 tools/create_sanitizer_learning_examples.py`.

Source: `src/defense/severi_detectors.py` (isolation_forest_scores, spectral_signature_scores, hdbscan_severi_scores_and_mask, removal_metrics).
