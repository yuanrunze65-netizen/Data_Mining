"""Unsupervised thyroid screening trained only on the normal control group.

Every detector is fitted on train-set.csv, which contains healthy subjects only.
Decision thresholds are calibrated by five-fold cross-fitting inside that same
normal group, so the quoted false-positive rate is measured on subjects the
detector has not been fitted on. test-set.csv is scored once and its labels are
read at evaluation time only.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import EmpiricalCovariance
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "DM_2026_Dataset"
RESULTS_DIR = PROJECT_ROOT / "results"
SEED = 2026
FEATURES = [f"feature_{index}" for index in range(1, 7)]
DETECTORS = ("Mahalanobis", "Diagonal distance", "Gaussian mixture",
             "Isolation forest", "Local outlier factor", "One-class SVM")
ENSEMBLE_MEMBERS = ("Isolation forest", "Gaussian mixture", "Diagonal distance")
ALPHA = 0.01
FOLDS = 5
BOOTSTRAP = 400


def default_root(base):
    """The data layout uses DM_2026_Dataset/thyroid/thyroid; accept a flat copy too."""
    nested = base / "thyroid" / "thyroid"
    if (nested / "train-set.csv").exists():
        return nested
    return base / "thyroid"


def choose_components(values, low=2, high=4):
    """Pick the mixture size with the highest silhouette on the control group."""
    best = (0.0, 2)
    for components in range(low, high + 1):
        labels = KMeans(components, n_init=10, random_state=SEED).fit_predict(values)
        from sklearn.metrics import silhouette_score
        score = silhouette_score(values, labels)
        if score > best[0]:
            best = (score, components)
    return best[1], best[0]


def score_mahalanobis(train, query):
    return EmpiricalCovariance().fit(train).mahalanobis(query)


def score_diagonal(train, query):
    centre = train.mean(axis=0)
    scale = train.std(axis=0) + 1e-9
    return (((query - centre) / scale) ** 2).sum(axis=1)


def raw_scores(name, train, query, components, seed=SEED):
    """Return one-class scores where a larger value means more abnormal."""
    if name == "Mahalanobis":
        return score_mahalanobis(train, query)
    if name == "Diagonal distance":
        return score_diagonal(train, query)
    if name == "Gaussian mixture":
        model = GaussianMixture(components, covariance_type="full", reg_covar=1e-3,
                                n_init=5, max_iter=500, random_state=seed).fit(train)
        return -model.score_samples(query)
    if name == "Isolation forest":
        model = IsolationForest(n_estimators=1000, max_samples=0.5, random_state=seed).fit(train)
        return -model.score_samples(query)
    if name == "Local outlier factor":
        model = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(train)
        return -model.score_samples(query)
    if name == "One-class SVM":
        model = OneClassSVM(nu=0.05, gamma="scale").fit(train)
        return -model.score_samples(query)
    raise KeyError(name)


def cross_fitted_scores(name, values, components, seed=SEED):
    """Out-of-fold scores so that the calibration sample is never self-scored."""
    folds = np.array_split(np.random.RandomState(seed).permutation(len(values)), FOLDS)
    held_out = np.empty(len(values))
    for fold in folds:
        mask = np.ones(len(values), dtype=bool)
        mask[fold] = False
        held_out[fold] = raw_scores(name, values[mask], values[fold], components, seed)
    return held_out


def tail_probability(reference, values):
    """Right-tail empirical p-value of every value under the reference sample."""
    ordered = np.sort(reference)
    count = len(ordered) - np.searchsorted(ordered, values, side="left")
    return (count + 1.0) / (len(ordered) + 1.0)


def bootstrap(labels, values, predicted, repeats=BOOTSTRAP, seed=SEED):
    generator = np.random.RandomState(seed)
    collected = {"AUROC": [], "AP": [], "F1": []}
    for _ in range(repeats):
        index = generator.randint(0, len(labels), len(labels))
        sample = labels[index]
        if sample.min() == sample.max():
            continue
        collected["AUROC"].append(roc_auc_score(sample, values[index]))
        collected["AP"].append(average_precision_score(sample, values[index]))
        collected["F1"].append(f1_score(sample, predicted[index], zero_division=0))
    return {key: [float(np.percentile(entry, 2.5)), float(np.percentile(entry, 97.5))]
            for key, entry in collected.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=default_root(DATA_ROOT))
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    train_frame = pd.read_csv(args.root / "train-set.csv")
    test_frame = pd.read_csv(args.root / "test-set.csv")
    controls = train_frame[FEATURES].values.astype(np.float64)
    query = test_frame[FEATURES].values.astype(np.float64)
    selected = "Gaussian mixture"  # Predefined reference for the score plot.

    components, silhouette = choose_components(controls)
    print(f"mixture components {components} (silhouette {silhouette:.3f})", flush=True)

    scores, thresholds, calibration = {}, {}, {}
    for name in DETECTORS:
        start = time.time()
        scores[name] = raw_scores(name, controls, query, components, args.seed)
        calibration[name] = cross_fitted_scores(name, controls, components, args.seed)
        thresholds[name] = float(np.quantile(calibration[name], 1.0 - args.alpha))
        print(f"{name:22s} threshold {thresholds[name]:9.3f}  ({time.time() - start:.1f}s)", flush=True)

    evidence = {name: -np.log(tail_probability(calibration[name], scores[name]))
                for name in ENSEMBLE_MEMBERS}
    scores["Evidence ensemble"] = np.mean([evidence[name] for name in ENSEMBLE_MEMBERS], axis=0)
    reference = {name: -np.log(tail_probability(calibration[name], calibration[name]))
                 for name in ENSEMBLE_MEMBERS}
    thresholds["Evidence ensemble"] = float(np.quantile(
        np.mean([reference[name] for name in ENSEMBLE_MEMBERS], axis=0), 1.0 - args.alpha))

    labels = test_frame["label"].values.astype(int)
    # Compare exact measurement vectors only. Patient identifiers are unavailable.
    train_keys = pd.MultiIndex.from_frame(train_frame[FEATURES])
    test_keys = pd.MultiIndex.from_frame(test_frame[FEATURES])
    overlap = test_keys.isin(train_keys)
    checks = []
    for dedup in (False, True):
        x = controls[~train_keys.duplicated()] if dedup else controls
        values, cut = scores[selected], thresholds[selected]
        if dedup:
            values = raw_scores(selected, x, query, components, args.seed)
            reference_cv = cross_fitted_scores(selected, x, components, args.seed)
            cut = np.quantile(reference_cv, 1.0 - args.alpha)
        for exclude in (False, True):
            keep = ~overlap if exclude else np.ones(len(query), dtype=bool)
            y, z = labels[keep], values[keep]
            pred = z >= cut
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            checks.append(dict(unique_train=dedup, exclude_seen_test=exclude,
                               train_n=len(x), test_n=len(y), threshold=cut,
                               AUROC=roc_auc_score(y, z), AP=average_precision_score(y, z),
                               F1=f1_score(y, pred), TP=tp, FP=fp, FN=fn, TN=tn))
    pd.DataFrame(checks).to_csv(args.output / "thyroid_duplicates.csv", index=False, encoding="utf-8-sig")
    rows, detail = [], {}
    for name, values in scores.items():
        predicted = (values >= thresholds[name]).astype(int)
        tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
        interval = bootstrap(labels, values, predicted, seed=args.seed)
        rows.append((
            name,
            float(roc_auc_score(labels, values)),
            float(average_precision_score(labels, values)),
            float(accuracy_score(labels, predicted)),
            float(precision_score(labels, predicted, zero_division=0)),
            float(recall_score(labels, predicted, zero_division=0)),
            float(f1_score(labels, predicted, zero_division=0)),
            float(tn / (tn + fp)),
            int(tp), int(fp), int(fn), int(tn),
        ))
        detail[name] = interval
    # Screening is a decision problem, so the operating-point F1 ranks the
    # candidates; AP breaks ties between detectors of similar F1.
    rows.sort(key=lambda entry: (-entry[6], -entry[2]))

    with (args.output / "thyroid_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "AUROC", "AP", "Accuracy", "Precision", "Recall",
                         "F1", "Specificity", "TP", "FP", "FN", "TN"])
        writer.writerows(rows)

    frame = pd.DataFrame({"label": labels})
    for name, values in scores.items():
        frame[name] = values
        frame[f"{name} prediction"] = (values >= thresholds[name]).astype(int)
    frame.to_csv(args.output / "thyroid_scores.csv", index=False, encoding="utf-8-sig")

    # Operating-point sensitivity: how F1 moves with the nominal false-positive budget.
    sensitivity = []
    for alpha in (0.005, 0.01, 0.02, 0.05):
        entry = {"alpha": alpha}
        for name in scores:
            if name == "Evidence ensemble":
                reference_scores = np.mean([reference[key] for key in ENSEMBLE_MEMBERS], axis=0)
            else:
                reference_scores = calibration[name]
            cut = float(np.quantile(reference_scores, 1.0 - alpha))
            entry[name] = float(f1_score(labels, (scores[name] >= cut).astype(int), zero_division=0))
        sensitivity.append(entry)

    summary = {
        "preprocessing": {"features": FEATURES, "scaling": "none, indicators arrive on a common scale",
                          "train_rows": int(len(controls)), "test_rows": int(len(query)),
                          "mixture_components": components, "mixture_silhouette": float(silhouette)},
        "prevalence": {"test_positive": int(labels.sum()), "test_negative": int((1 - labels).sum()),
                       "rate": float(labels.mean())},
        "alpha": args.alpha, "folds": FOLDS, "bootstrap": BOOTSTRAP,
        "thresholds": thresholds,
        "metrics": {row[0]: {"AUROC": row[1], "AP": row[2], "Accuracy": row[3],
                             "Precision": row[4], "Recall": row[5], "F1": row[6],
                             "Specificity": row[7],
                             "confusion": {"TP": row[8], "FP": row[9], "FN": row[10], "TN": row[11]},
                             "ci95": detail[row[0]]}
                    for row in rows},
        "sensitivity": sensitivity,
        "selected": selected,
    }
    (args.output / "thyroid_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({row[0]: {"AUROC": round(row[1], 4), "AP": round(row[2], 4),
                               "F1": round(row[6], 4), "TP": row[8], "FP": row[9], "FN": row[10]}
                      for row in rows}, indent=2, ensure_ascii=False))
    print("selected:", selected)


if __name__ == "__main__":
    main()
