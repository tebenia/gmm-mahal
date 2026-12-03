"""Small inspectable CSV lessons using this project's actual sanitizer functions."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.defense.severi_detectors import (
    hdbscan_severi_scores_and_mask,
    isolation_forest_scores,
    minmax_vector,
    removal_metrics,
    safe_cluster_silhouettes,
    spectral_default_remove_mask,
    spectral_signature_scores,
)

OUT = ROOT / "outputs/sanitizer_learning_examples"


def csv(name, df):
    df.to_csv(OUT / name, index=False, float_format="%.6f")


def average_extra_path(n):
    n = np.asarray(n, dtype=float)
    result = np.zeros_like(n)
    result[n == 2] = 1
    mask = n > 2
    result[mask] = 2 * (np.log(n[mask] - 1) + np.euler_gamma) - 2 * (n[mask] - 1) / n[mask]
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    # Ground truth describes an invented teaching scenario, not measured EMBER data.
    clean = np.concatenate([
        rng.normal((10, 10), .30, size=(18, 2)),
        rng.normal((13, 11), .25, size=(12, 2)),
        rng.normal((21, 9), .15, size=(6, 2)),
    ])
    raw = np.round(np.concatenate([clean, np.full((4, 2), 24.0)]), 2)
    poison = np.arange(40) >= 36
    ids = [f"B{i+1:02d}" for i in range(36)] + [f"P{i+1:02d}" for i in range(4)]
    groups = ["clean_common_A"] * 18 + ["clean_common_B"] * 12 + ["clean_rare_group"] * 6 + ["poisoned_example"] * 4
    base = pd.DataFrame({"sample_id": ids, "training_label": 0, "is_poisoned_EVALUATION_ONLY": poison.astype(int), "teaching_group_NOT_INPUT": groups, "f1": raw[:, 0], "f2": raw[:, 1]})
    csv("01_benign_labeled_samples.csv", base)
    scaler = MinMaxScaler(feature_range=(-1, 1))
    X = scaler.fit_transform(raw).astype(np.float32)
    scaled = base[["sample_id"]].copy()
    scaled["f1_scaled"] = X[:, 0]
    scaled["f2_scaled"] = X[:, 1]
    csv("02_scaled_detector_inputs.csv", scaled)
    csv("03_preprocessing.csv", pd.DataFrame({"feature": ["f1", "f2"], "minimum": scaler.data_min_, "maximum": scaler.data_max_, "formula": ["-1 + 2*(value-minimum)/(maximum-minimum)"] * 2}))
    common = base[["sample_id", "is_poisoned_EVALUATION_ONLY"]].copy()

    scores, removed, model = isolation_forest_scores(X, contamination=.10, random_state=42)
    lengths, leaf_sizes = [], []
    for tree, features in zip(model.estimators_, model.estimators_features_):
        xx = X[:, features]
        leaf = tree.apply(xx)
        depth = np.asarray(tree.decision_path(xx).sum(axis=1)).ravel() - 1
        n_leaf = tree.tree_.n_node_samples[leaf]
        lengths.append(depth + average_extra_path(n_leaf))
        leaf_sizes.append(n_leaf)
    mean_path = np.mean(lengths, axis=0)
    reconstructed = 2 ** (-mean_path / float(average_extra_path(np.array([model.max_samples_]))[0]))
    np.testing.assert_allclose(scores, reconstructed, atol=1e-10)
    if_frame = common.copy()
    if_frame["mean_adjusted_isolation_path"] = mean_path
    if_frame["suspicious_score"] = scores
    if_frame["score_threshold"] = -model.offset_
    if_frame["remove"] = removed.astype(int)
    csv("04_isolation_forest_scores.csv", if_frame.sort_values("suspicious_score", ascending=False))
    traces = []
    tree = model.estimators_[0].tree_
    for i in [0, 30, 36]:
        node, step = 0, 0
        while tree.children_left[node] != tree.children_right[node]:
            feature = tree.feature[node]
            value = float(X[i, feature])
            threshold = tree.threshold[node]
            goes_left = value <= threshold
            traces.append({"sample_id": ids[i], "tree": 1, "step": step, "feature": f"f{feature+1}_scaled", "value": value, "split_threshold": threshold, "decision": "left: value <= threshold" if goes_left else "right: value > threshold", "rows_in_node": int(tree.n_node_samples[node])})
            node = tree.children_left[node] if goes_left else tree.children_right[node]
            step += 1
        traces.append({"sample_id": ids[i], "tree": 1, "step": step, "feature": "LEAF", "value": None, "split_threshold": None, "decision": "stop; extra path adjustment accounts for remaining rows", "rows_in_node": int(tree.n_node_samples[node])})
    csv("05_isolation_tree_walkthrough.csv", pd.DataFrame(traces))

    centered = X - X.mean(axis=0, keepdims=True)
    _, singular_values, vh = np.linalg.svd(centered, full_matrices=False)
    projection = centered @ vh[0]
    spectral_scores = spectral_signature_scores(X)
    np.testing.assert_allclose(spectral_scores, projection ** 2, atol=1e-7)
    spectral_remove = spectral_default_remove_mask(scores=spectral_scores, poison_mask_benign=np.zeros(40, dtype=bool), spectral_oracle_poison_count=False, removal_percent=10)
    spectral = common.copy()
    spectral["f1_centered"] = centered[:, 0]
    spectral["f2_centered"] = centered[:, 1]
    spectral["top_direction_f1"] = vh[0, 0]
    spectral["top_direction_f2"] = vh[0, 1]
    spectral["signed_projection"] = projection
    spectral["squared_projection_score"] = spectral_scores
    spectral["remove_top_4_rows"] = spectral_remove.astype(int)
    csv("06_spectral_signature_calculation.csv", spectral.sort_values("squared_projection_score", ascending=False))

    hdb_kwargs = dict(total_train_rows=80, min_cluster_size=3, min_cluster_percent=.5, min_samples=2, min_samples_percent=.1, threshold_max_percent=10, min_keep=.2, random_state=42)
    result = hdbscan_severi_scores_and_mask(X, poison_mask_benign=np.zeros(40, dtype=bool), **hdb_kwargs)
    # Poison labels are deliberately withheld even though the helper accepts them.
    result_check = hdbscan_severi_scores_and_mask(X, poison_mask_benign=poison, **hdb_kwargs)
    np.testing.assert_array_equal(result["remove_mask"], result_check["remove_mask"])
    silhouettes, cluster_means, status = safe_cluster_silhouettes(X, result["labels"])
    if status != "computed":
        raise RuntimeError("This lesson requires a multi-cluster silhouette example")
    expanded = result["cluster_avg_silhouette"]
    normalized = minmax_vector(expanded, (0, 1))
    draws = np.random.RandomState(42).random_sample(40)
    np.testing.assert_allclose(result["keep_probability"], np.clip(1 - normalized + .2, 0, 1))
    np.testing.assert_array_equal(result["remove_mask"], result["keep_probability"] < draws)
    hdb = common.copy()
    hdb["cluster_id"] = result["labels"]
    sizes = {int(k): int(np.sum(result["labels"] == k)) for k in np.unique(result["labels"])}
    hdb["cluster_size"] = [sizes[int(k)] for k in result["labels"]]
    hdb["row_silhouette"] = silhouettes
    hdb["cluster_mean_silhouette"] = [cluster_means[int(k)] for k in result["labels"]]
    hdb["eligible_small_cluster_max8"] = hdb["cluster_size"] <= 8
    hdb["size_adjusted_cluster_silhouette"] = expanded
    hdb["normalized_cluster_silhouette"] = normalized
    hdb["keep_probability"] = result["keep_probability"]
    hdb["removal_probability_score"] = result["scores"]
    hdb["seed42_random_draw"] = draws
    hdb["remove_if_draw_exceeds_keep_probability"] = result["remove_mask"].astype(int)
    csv("07_hdbscan_row_decisions.csv", hdb)
    clusters = []
    for k, size in sizes.items():
        m = result["labels"] == k
        clusters.append({"cluster_id": k, "rows": size, "mean_silhouette": cluster_means[k], "eligible_small_cluster": size <= 8, "keep_probability": float(result["keep_probability"][m][0]), "removed_rows": int(result["remove_mask"][m].sum()), "poisoned_rows_EVALUATION_ONLY": int(poison[m].sum()), "removed_poisoned_EVALUATION_ONLY": int((result["remove_mask"] & poison & m).sum())})
    csv("08_hdbscan_cluster_summary.csv", pd.DataFrame(clusters))

    metrics = []
    for method, mask in [("Isolation Forest", removed), ("Spectral Signature", spectral_remove), ("HDBSCAN Severi-style", result["remove_mask"])]:
        metrics.append({"method": method, **removal_metrics(poison, mask)})
    metrics = pd.DataFrame(metrics)
    metrics["poison_recall_percent"] = metrics.poison_recall * 100
    metrics["clean_false_positive_percent"] = metrics.clean_false_positive_rate * 100
    metrics["removal_precision_percent"] = metrics.removed_poisoned_rows / metrics.removed_rows.replace(0, np.nan) * 100
    csv("09_defense_comparison.csv", metrics)
    config = {"data": "SYNTHETIC teaching example; not EMBER results", "benign_labeled_rows": 40, "clean_rows": 36, "poisoned_rows": 4, "hypothetical_full_train_rows": 80, "explanation": "The full-training-row count is supplied only to resolve HDBSCAN size thresholds; the other 40 hypothetical malware rows are not supplied to any detector.", "features": "Two preselected generic features; no SHAP computation or automatic feature discovery in this lesson", "scaling": "MinMaxScaler(-1,1), matching project sanitizer input preprocessing", "IF": {"contamination": .10, "random_state": 42, "trees": len(model.estimators_), "max_samples": int(model.max_samples_)}, "spectral": {"removal_percent": 10, "oracle_poison_count": False, "top_singular_vector": vh[0].tolist(), "singular_values": singular_values.tolist()}, "HDBSCAN": {**hdb_kwargs, **result["details"]}, "warning": "Toy IF contamination and spectral removal are 10%, not the paper's 2%. Toy HDBSCAN absolute cluster parameters are 3 and 2, not paper-derived percentages. Do not compare these toy rates to published results.", "code_source": "src/defense/severi_detectors.py"}
    (OUT / "settings.json").write_text(json.dumps(config, indent=2))
    guide = [
        ["01_benign_labeled_samples.csv", "Start here: 40 benign-labeled rows, f1/f2, plus evaluation-only poison labels."],
        ["02_scaled_detector_inputs.csv", "The exact two columns passed to all three detectors, after MinMax scaling."],
        ["03_preprocessing.csv", "Feature min/max and the scaling formula."],
        ["04_isolation_forest_scores.csv", "Mean adjusted path, actual forest anomaly score, threshold, and removal."],
        ["05_isolation_tree_walkthrough.csv", "Follow real splits in the first tree for B01, B31 and P01."],
        ["06_spectral_signature_calculation.csv", "Centered coordinates -> top direction -> projection -> squared score -> removal."],
        ["07_hdbscan_row_decisions.csv", "Cluster geometry -> keep probability -> random draw -> actual removal decision."],
        ["08_hdbscan_cluster_summary.csv", "Small-cluster filtering can also remove a legitimate rare group."],
        ["09_defense_comparison.csv", "Counts and evaluation metrics calculated after the decisions."],
    ]
    csv("00_file_guide.csv", pd.DataFrame(guide, columns=["file", "purpose"]))
    readme = f"""# Sanitizer Learning Examples

These are **synthetic numerical teaching examples**, not actual EMBER samples or paper results. The numbers are small, but the scores and decisions are computed with the project's actual sanitizer functions. Open `00_file_guide.csv`, then follow the numbered files in Excel.

## What the detector sees

All 40 rows have training label 0 (benign), including four invented poisoned examples. The detector receives ONLY scaled f1/f2. `is_poisoned_EVALUATION_ONLY` and `teaching_group_NOT_INPUT` never enter model fitting. The lesson begins after feature selection: f1/f2 stand in for preselected coordinates, not a SHAP matrix. Forty hypothetical malware rows explain `total_train_rows=80`; those rows are not part of this detector lesson.

Use the same sample_id across files. B01 is ordinary clean data, B31 is from a rare but clean group, and P01 is an invented poisoned row. A row can be suspicious without being poisoned.

## 1. Preprocessing

For each feature: scaled = -1 + 2*(value-min)/(max-min). This matches our sanitizer's MinMax scaling, NOT StandardScaler. File 03 supplies the exact min/max. File 02 is the actual detector input.

## 2. Isolation Forest

Random trees split feature values. Samples requiring shorter isolation paths tend to have higher anomaly scores. File 05 shows real decisions from one fitted tree; the forest uses {len(model.estimators_)} trees. File 04 gives the mean path with a correction when a leaf contains multiple rows. The actual score is 2^(-mean_adjusted_path / c(max_samples)); larger means more suspicious. The saved score_threshold is -model.offset_. Predict -1 means remove. Contamination is a decision-budget setting, not knowledge of which rows are poisoned. Our reconstructed scores were numerically checked against sklearn's actual score_samples.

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
"""
    (OUT / "README.md").write_text(readme)
    with zipfile.ZipFile(OUT / "sanitizer_learning_examples.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.iterdir()):
            if p.suffix in {".csv", ".md", ".json"}:
                z.write(p, p.name)
    print(metrics[["method", "removed_rows", "removed_poisoned_rows", "removed_clean_rows", "poison_recall_percent", "clean_false_positive_percent"]].to_string(index=False))
    print("Saved", OUT)


if __name__ == "__main__":
    main()
