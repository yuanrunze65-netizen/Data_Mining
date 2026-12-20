"""Rebuild the report figures for the weather and thyroid experiments.

Reads the frozen prediction files written by the two task scripts, so the
figures can be regenerated without refitting anything.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_curve)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = PROJECT_ROOT / "DM_2026_Dataset"
RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR = PROJECT_ROOT / "_work"
COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#724E91", "#D55E00"]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", pad_inches=0.045)
    plt.close(fig)


def weather_series(root, output):
    import pandas as pd
    raw = pd.read_csv(root / "weather.csv", encoding="utf-8-sig")
    raw["date"] = pd.to_datetime(raw["date"], format="%Y/%m/%d %H:%M")
    series = raw.drop_duplicates("date").set_index("date")["CO2 (ppm)"].sort_index()
    frame = series.mask(series <= -900).asfreq("10min").interpolate("time").to_numpy()
    days = np.arange(len(frame)) * 10 / 60 / 24
    total = days[-1]

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.25), layout="constrained",
                             gridspec_kw={"width_ratios": [2.0, 1.0]})
    ax = axes[0]
    ax.axvspan(0, total * 0.70, color="#EAF3DE", lw=0)
    ax.axvspan(total * 0.70, total * 0.80, color="#FAEEDA", lw=0)
    ax.axvspan(total * 0.80, total, color="#E6F1FB", lw=0)
    ax.plot(days, frame, color=COLOURS[0], lw=0.45)
    ax.set(xlabel="Elapsed time (days)", ylabel="CO$_2$ (ppm)", xlim=(0, total), ylim=(min(392, frame.min()-2), max(548, frame.max()+2)))
    ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax.grid(alpha=0.15)
    for label, centre, colour in (("Train", 0.35, "#3B6D11"), ("Valid", 0.75, "#854F0B"),
                                  ("Test", 0.90, "#185FA5")):
        ax.text(total * centre, 540, label, ha="center", va="top", fontsize=7.4, color=colour)
    ax.set_title("(a) Full record, 10-minute resolution", pad=4)

    ax = axes[1]
    start = int(0.55 * len(frame))
    span = 7 * 144
    segment = np.arange(span) / 144
    ax.plot(segment, frame[start:start + span], color=COLOURS[0], lw=0.7)
    ax.set(xlabel="Days", ylabel="CO$_2$ (ppm)")
    ax.set_xticks([0, 2, 4, 6])
    ax.grid(alpha=0.15)
    ax.set_title("(b) One week, diurnal cycle", pad=4)
    save(fig, output / "weather_series.pdf")


def weather_predictions(results, output, metrics):
    data = np.load(results / "weather_predictions.npz")
    summary = __import__("json").loads((metrics / "weather_summary.json").read_text(encoding="utf-8"))
    model = data[summary["selected"].replace(" ", "_")]
    end, target, anchor = data["end"], data["target"], data["anchor"]
    test = data["test"]
    span = 4 * 144
    index = np.flatnonzero(test)[:span]

    fig = plt.figure(figsize=(6.7, 2.35), layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=[2.35, 1.0, 1.0], wspace=0.06)
    ax = fig.add_subplot(grid[0, 0])
    ax.plot(np.arange(len(index)) / 144, target[index], color="#222222", lw=0.85, label="Observed")
    ax.plot(np.arange(len(index)) / 144, model[index], color=COLOURS[0], lw=0.8,
            label=summary["selected"])
    ax.plot(np.arange(len(index)) / 144, anchor[index], color=COLOURS[3], lw=0.6, ls="--", label="Persistence")
    ax.set(xlabel="Days from the start of the test block", ylabel="CO$_2$ (ppm)",
           ylim=(target[index].min() - 3, target[index].max() + 9))
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.grid(alpha=0.15)
    ax.legend(loc="upper center", fontsize=7.4, frameon=True, ncol=3, columnspacing=0.8,
              handlelength=1.4)
    ax.set_title("(a) Four days of the test block", pad=4)

    ax = fig.add_subplot(grid[0, 1])
    index = np.flatnonzero(test)
    ax.scatter(target[index], model[index], s=3.5, color=COLOURS[0], alpha=0.5, lw=0)
    low, high = target[index].min(), target[index].max()
    ax.plot([low, high], [low, high], color=".4", lw=0.6, ls="--")
    ax.set(xlabel="Observed (ppm)", ylabel="Predicted (ppm)")
    ax.set_title("(b) One-step pairs", pad=4)
    ax.grid(alpha=0.15)

    ax = fig.add_subplot(grid[0, 2])
    residual = target[test] - model[test]
    ax.hist(residual, bins=60, color=COLOURS[0], alpha=0.85, lw=0)
    ax.axvline(0, color=".35", lw=0.6)
    ax.set(xlabel="Residual (ppm)", ylabel="Windows")
    ax.set_title("(c) Test residuals", pad=4)
    ax.grid(alpha=0.15)
    save(fig, output / "weather_predictions.pdf")


def weather_paired(results, output):
    """Plot paired error reductions; positive values favour the second model."""
    labels = {"persistence_to_E": "Persistence to E",
              "D_to_E_weather": "D to E  (weather)",
              "C_to_F_weather": "C to F  (weather)",
              "F_to_E_calendar": "F to E  (calendar)",
              "E_to_ensemble": "E to ensemble"}
    rows = read_csv(results / "weather_paired.csv")
    fig, ax = plt.subplots(figsize=(3.33, 1.52), layout="constrained")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E1E7EB", linewidth=0.55)
    ax.axvline(0, color="#263747", lw=0.85)
    for y, row in enumerate(rows):
        gain, lo, hi = (float(row[k]) for k in ("rmse_reduction", "lower_95", "upper_95"))
        colour = COLOURS[0] if lo > 0 else "#596774"
        ax.hlines(y, lo, hi, color=colour, lw=1.35)
        ax.plot([lo, hi], [y, y], "|", color=colour, markersize=4)
        ax.plot(gain, y, "o", color=colour, markersize=4)
    ax.set_yticks(range(len(rows)), [labels[row["comparison"]] for row in rows])
    ax.set(ylim=(len(rows) - 0.5, -0.5), xlim=(-0.025, 0.23),
           xlabel="Reduction in test RMSE (ppm)")
    ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20])
    ax.tick_params(axis="y", length=0)
    ax.spines[["left", "right", "top"]].set_visible(False)
    save(fig, output / "weather_paired.pdf")


def thyroid_scores(results, output):
    rows = read_csv(results / "thyroid_scores.csv")
    labels = np.array([int(row["label"]) for row in rows])
    summary = __import__("json").loads((results / "thyroid_summary.json").read_text(encoding="utf-8"))
    selected = summary["selected"]
    scores = np.array([float(row[selected]) for row in rows])
    threshold = summary["thresholds"][selected]
    predicted = np.array([int(row[f"{selected} prediction"]) for row in rows])

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.3), layout="constrained",
                             gridspec_kw={"width_ratios": [1.45, 1.0]})
    ax = axes[0]
    positive = scores[labels == 0]
    negative = scores[labels == 1]
    bins = np.logspace(np.log10(scores.min() * 0.99), np.log10(scores.max() * 1.01), 44)
    ax.hist(positive, bins=bins, color="#B4B2A9", alpha=0.95, lw=0, label="Healthy")
    ax.hist(negative, bins=bins, color=COLOURS[5], alpha=0.85, lw=0, label="Diseased")
    ax.axvline(threshold, color=COLOURS[0], lw=0.9, ls="--")
    ax.set_xscale("log")
    ax.set(xlabel="Score (negative log-likelihood under the normal model)", ylabel="Subjects")
    ax.text(threshold * 1.12, ax.get_ylim()[1] * 0.55, "threshold", fontsize=7.4, color=COLOURS[0])
    ax.set_yscale("log")
    ax.legend(loc="upper right", fontsize=7.4)
    ax.grid(alpha=0.15, which="both")
    ax.set_title("(a) Score distribution", pad=4)

    ax = axes[1]
    table = confusion_matrix(labels, predicted, labels=[0, 1])
    ax.imshow(table, cmap=LinearSegmentedColormap.from_list("blues", ["#FFFFFF", "#85B7EB", "#185FA5"]),
              aspect="auto")
    for (row, column), value in np.ndenumerate(table):
        ax.text(column, row, f"{value}", ha="center", va="center", fontsize=7.5,
                color="white" if value > table.max() / 2 else "#142436")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Healthy", "Diseased"],
           yticklabels=["Healthy", "Diseased"], xlabel="Predicted", ylabel="Actual")
    ax.set_title("(b) Confusion at 1% budget", pad=4)
    save(fig, output / "thyroid_scores.pdf")


def thyroid_curves(results, output):
    rows = read_csv(results / "thyroid_scores.csv")
    labels = np.array([int(row["label"]) for row in rows])
    methods = ["Gaussian mixture", "Isolation forest", "Mahalanobis", "One-class SVM"]
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.45), layout="constrained")
    for method, colour in zip(methods, COLOURS):
        values = np.array([float(row[method]) for row in rows])
        fpr, tpr, _ = roc_curve(labels, values)
        precision, recall, _ = precision_recall_curve(labels, values)
        axes[0].plot(fpr, tpr, color=colour, lw=1.0,
                     label=f"{method} ({average_precision_score(labels, values):.3f})")
        axes[1].step(recall, precision, where="post", color=colour, lw=1.0)
    axes[0].plot([0, 1], [0, 1], color=".6", lw=0.6, ls="--")
    axes[1].axhline(labels.mean(), color=".6", lw=0.6, ls="--")
    axes[0].set(xlabel="False-positive rate", ylabel="True-positive rate", xlim=(-0.02, 1.02),
                ylim=(-0.02, 1.02))
    axes[0].set_title("(a) ROC", pad=4)
    axes[0].legend(loc="lower right", fontsize=7.4, title="Average precision", title_fontsize=7.4)
    axes[1].set(xlabel="Recall", ylabel="Precision", xlim=(-0.02, 1.02), ylim=(0, 1.02))
    axes[1].set_title("(b) Precision-recall", pad=4)
    for ax in axes:
        ax.grid(alpha=0.15)
    save(fig, output / "thyroid_curves.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "report" / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    font_path = args.root / "course-report-template" / "fonts" / "times.ttf"
    if not font_path.exists():
        font_path = PROJECT_ROOT / "report" / "fonts" / "times.ttf"
    font_manager.fontManager.addfont(font_path)
    family = font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams.update({"font.family": family, "font.size": 7.5, "pdf.fonttype": 42,
                         "axes.linewidth": 0.6, "lines.linewidth": 1.1,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "axes.titlesize": 7.5, "legend.frameon": False,
                         "mathtext.fontset": "custom",
                         "mathtext.rm": family, "mathtext.it": f"{family}:italic",
                         "mathtext.bf": f"{family}:bold", "mathtext.default": "regular",
                         "axes.unicode_minus": False})

    weather_series(args.root, args.output)
    weather_predictions(args.cache, args.output, args.results)
    weather_paired(args.results, args.output)
    thyroid_scores(args.results, args.output)
    thyroid_curves(args.results, args.output)
    print("figures written to", args.output)


if __name__ == "__main__":
    main()
