"""One-step-ahead CO2 forecasting from a two-hour multivariate weather window.

The pipeline reads weather.csv, repairs the station's -9999 sentinel values,
cuts the record into 12-step windows, scales ridge and GRU inputs and predicts
CO2 at t+1 from the window ending at t. All learnable models forecast the
increment CO2(t+1)-CO2(t); the persistence baseline is the degenerate case with
a zero increment, so every entry of the comparison table shares one target.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "DM_2026_Dataset"
WORK_DIR = PROJECT_ROOT / "_work"
RESULTS_DIR = PROJECT_ROOT / "results"
SEED = 2026
WINDOW = 12
TARGET = "CO2 (ppm)"
SENTINEL = -900.0
TRAIN_FRACTION, VALID_FRACTION = 0.70, 0.10


class SequenceRegressor:
    """One-layer GRU over the 12x21 window, implemented with PyTorch."""

    def __init__(self, channels, hidden):
        import torch
        from torch import nn

        self.torch = torch
        self.gru = nn.GRU(channels, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def parameters(self):
        return list(self.gru.parameters()) + list(self.head.parameters())

    def __call__(self, inputs):
        output, _ = self.gru(inputs)
        return self.head(output[:, -1]).squeeze(-1)

    def state_dict(self):
        merged = {f"gru.{key}": value for key, value in self.gru.state_dict().items()}
        merged.update({f"head.{key}": value for key, value in self.head.state_dict().items()})
        return merged

    def load_state_dict(self, state):
        self.gru.load_state_dict({key[4:]: value for key, value in state.items() if key.startswith("gru.")})
        self.head.load_state_dict({key[5:]: value for key, value in state.items() if key.startswith("head.")})

    def train(self):
        self.gru.train()
        self.head.train()

    def eval(self):
        self.gru.eval()
        self.head.eval()


def load_frame(root):
    """Return the repaired 10-minute frame, an audit, and the interpolated stamps."""
    raw = pd.read_csv(root / "weather.csv", encoding="utf-8-sig")
    raw["date"] = pd.to_datetime(raw["date"], format="%Y/%m/%d %H:%M")
    audit = {"rows_raw": int(len(raw)), "duplicate_timestamps": int(raw["date"].duplicated().sum())}
    frame = raw.drop_duplicates("date").set_index("date").sort_index()
    frame = frame.apply(pd.to_numeric, errors="coerce")
    sentinels = frame <= SENTINEL
    audit["sentinel_values"] = {name: int(count) for name, count in sentinels.sum().items() if count}
    frame = frame.mask(sentinels)
    grid = pd.date_range(frame.index[0], frame.index[-1], freq="10min")
    audit["rows_on_grid"] = int(len(grid))
    audit["missing_steps"] = int(len(grid) - len(frame))
    absent = grid.difference(frame.index)
    repaired = frame.index[sentinels.any(axis=1).values].union(absent)
    frame = frame.reindex(grid).interpolate(method="time", limit_direction="both")
    audit["missing_after_repair"] = int(frame.isna().sum().sum())
    audit["repaired_points"] = int(len(repaired))
    flags = grid.isin(repaired).astype(int)
    longest, run = 0, 0
    for flag in flags:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    audit["longest_repair_hours"] = round(longest * 10 / 60, 1)
    return frame, audit, repaired


def build_windows(frame, window):
    """Assemble the engineered matrix, the sequence tensor and the targets."""
    values = frame.values.astype(np.float64)
    column = list(frame.columns).index(TARGET)
    end = np.arange(window - 1, len(frame) - 1)
    sequence = np.stack([values[end - lag] for lag in range(window - 1, -1, -1)], axis=1)
    target = values[end + 1, column]
    anchor = values[end, column]

    co2 = frame[TARGET].values
    delta = frame[TARGET].diff().values
    tod = (frame.index.hour * 6 + frame.index.minute // 10).values
    doy = frame.index.dayofyear.values
    blocks = {}
    for lag in range(window):
        blocks[f"co2_lag{lag}"] = co2[end - lag]
    for lag in range(window - 1):
        blocks[f"delta_lag{lag}"] = delta[end - lag]
    for size in (3, 6, 12):
        rolling = pd.Series(co2).rolling(size, min_periods=1)
        blocks[f"co2_mean{size}"] = rolling.mean().values[end]
        blocks[f"co2_std{size}"] = rolling.std().fillna(0.0).values[end]
        blocks[f"co2_min{size}"] = rolling.min().values[end]
        blocks[f"co2_max{size}"] = rolling.max().values[end]
        moves = pd.Series(delta).rolling(size - 1, min_periods=1)
        blocks[f"delta_mean{size}"] = moves.mean().values[end]
        blocks[f"delta_std{size}"] = moves.std().fillna(0.0).values[end]
    for harmonic in (1, 2, 4):
        blocks[f"tod_sin{harmonic}"] = np.sin(2 * np.pi * harmonic * tod / 144)[end]
        blocks[f"tod_cos{harmonic}"] = np.cos(2 * np.pi * harmonic * tod / 144)[end]
    blocks["doy_sin"] = np.sin(2 * np.pi * doy / 365)[end]
    blocks["doy_cos"] = np.cos(2 * np.pi * doy / 365)[end]
    for name in frame.columns:
        if name == TARGET:
            continue
        series = frame[name].values
        blocks[name] = series[end]
        blocks[f"{name}_mean12"] = pd.Series(series).rolling(12, min_periods=1).mean().values[end]
        blocks[f"{name}_change1"] = series[end] - series[end - 1]
        blocks[f"{name}_change3"] = series[end] - series[end - 3]
    return pd.DataFrame(blocks), sequence, target, anchor, end


def train_sequence_model(sequence, target, anchor, train, valid, hidden, seed=SEED):
    """Fit the GRU on standardised windows and return predictions plus the loss trace."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    mean = sequence[train].reshape(-1, sequence.shape[2]).mean(axis=0)
    scale = sequence[train].reshape(-1, sequence.shape[2]).std(axis=0) + 1e-9
    scaled = ((sequence - mean) / scale).astype(np.float32)
    increment = (target - anchor).astype(np.float32)

    model = SequenceRegressor(sequence.shape[2], hidden)
    optimiser = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.MSELoss()
    train_x, train_y = torch.from_numpy(scaled[train]), torch.from_numpy(increment[train])
    valid_x, valid_y = torch.from_numpy(scaled[valid]), torch.from_numpy(increment[valid])
    best_loss, best_state, stale, trace = np.inf, None, 0, []
    for _ in range(60):
        model.train()
        order = torch.randperm(len(train_x))
        for start in range(0, len(train_x), 256):
            batch = order[start:start + 256]
            optimiser.zero_grad()
            loss = loss_fn(model(train_x[batch]), train_y[batch])
            loss.backward()
            optimiser.step()
        model.eval()
        with torch.no_grad():
            validation = float(loss_fn(model(valid_x), valid_y))
        trace.append(validation)
        if validation < best_loss - 1e-6:
            best_loss, stale = validation, 0
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale > 8:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        prediction = model(torch.from_numpy(scaled)).numpy().astype(np.float64) + anchor
    return prediction, trace, best_loss


def equal_weight_ensemble(members, anchor):
    """Average the increment predictions of several model families."""
    return anchor + np.mean([prediction - anchor for prediction in members], axis=0)


def forest_model(seed=SEED):
    return ExtraTreesRegressor(
        n_estimators=400, min_samples_leaf=4, max_features=0.4,
        n_jobs=-1, random_state=seed,
    )


def temporal_checks(matrix, stamp, target, anchor, n_steps, test, best, prediction):
    """Expanding origins inside training, then a fixed-model test breakdown."""
    rows = []

    def record(phase, block, name, indices, estimates, train_size):
        y = target[indices]
        baseline = np.sqrt(mean_squared_error(y, anchor[indices]))
        rmse = np.sqrt(mean_squared_error(y, estimates))
        rows.append(dict(phase=phase, block=block, model=name, train_n=train_size,
                         first_grid_index=stamp[indices[0]], last_grid_index=stamp[indices[-1]],
                         n=len(indices), persistence_rmse=baseline, model_rmse=rmse,
                         gain_pct=100 * (1 - rmse / baseline)))

    for i, percentage in enumerate((50, 55, 60, 65), 1):
        start, stop = [n_steps * p // 100 for p in (percentage, percentage + 5)]
        fit = stamp < start
        ix = np.flatnonzero((stamp >= start) & (stamp < stop))
        model = forest_model().fit(matrix[fit], (target - anchor)[fit])
        record("expanding", i, "Extra trees", ix, anchor[ix] + model.predict(matrix[ix]), fit.sum())
    for i, ix in enumerate(np.array_split(np.flatnonzero(test), 5), 1):
        record("fixed", i, best, ix, prediction[ix], (stamp < int(n_steps * TRAIN_FRACTION)).sum())
    return pd.DataFrame(rows)


def feature_sets(columns):
    """A-E add one group at a time. F tests weather without calendar features."""
    lag = columns.str.startswith("co2_lag")
    delta = columns.str.startswith("delta_lag")
    co2 = columns.str.startswith(("co2_", "delta_"))
    calendar = columns.str.startswith(("tod_", "doy_"))
    groups = {"A": lag, "B": lag | delta, "C": co2, "D": co2 | calendar,
              "E": np.ones(len(columns), dtype=bool), "F": ~calendar}
    if [mask.sum() for mask in groups.values()] != [12, 23, 41, 49, 129, 121]:
        raise ValueError("Unexpected feature groups: check weather.csv and build_windows")
    return groups


def paired_days(stamp, target, test, comparisons):
    """Resample the same 144-step time blocks for both members of each pair."""
    # Blocks follow the original grid, so excluded windows leave gaps in their own day.
    days, group = np.unique(stamp[test] // 144, return_inverse=True)
    counts = np.bincount(group)
    draws = np.random.default_rng(SEED).integers(len(days), size=(5000, len(days)))
    sizes = counts[draws].sum(axis=1)

    def errors(prediction):
        squared = (target[test] - prediction[test]) ** 2
        sums = np.bincount(group, weights=squared)
        return np.sqrt(squared.mean()), np.sqrt(sums[draws].sum(axis=1) / sizes)

    rows = []
    for name, reference, candidate in comparisons:
        before, sample_before = errors(reference)
        after, sample_after = errors(candidate)
        low, high = np.percentile(sample_before - sample_after, [2.5, 97.5])
        rows.append(dict(comparison=name, seed=SEED, test_n=int(test.sum()), blocks=len(days),
                         draws=len(draws), reference_rmse=before, candidate_rmse=after,
                         rmse_reduction=before - after, lower_95=low, upper_95=high))
    return pd.DataFrame(rows)


def ablation(features, matrix, stamp, target, anchor, train, valid, test, predictions, output):
    """Post-selection diagnostics. Do not feed these test results into model selection."""
    groups = feature_sets(features.columns)
    increment = target - anchor
    rows, main = [], {}
    for seed in (SEED, SEED + 1, SEED + 2):
        for name, mask in groups.items():
            if seed == SEED and name == "E":
                estimates = predictions["Extra trees"]
            else:
                x = matrix[:, mask]
                model = forest_model(seed).fit(x[train], increment[train])
                estimates = anchor + model.predict(x)
            if seed == SEED:
                main[name] = estimates
            row = dict(group=name, seed=seed, features=int(mask.sum()))
            for split, indices in (("valid", valid), ("test", test)):
                residual = target[indices] - estimates[indices]
                row[split + "_rmse"] = np.sqrt(np.mean(residual ** 2))
                row[split + "_mae"] = np.mean(np.abs(residual))
            rows.append(row)
    pd.DataFrame(rows).to_csv(output / "weather_ablation.csv", index=False, encoding="utf-8-sig")
    comparisons = [
        ("persistence_to_E", anchor, main["E"]),
        ("D_to_E_weather", main["D"], main["E"]),
        ("C_to_F_weather", main["C"], main["F"]),
        ("F_to_E_calendar", main["F"], main["E"]),
    ]
    if "Equal-weight ensemble" in predictions:
        comparisons.append(("E_to_ensemble", main["E"], predictions["Equal-weight ensemble"]))
    paired_days(stamp, target, test, comparisons).to_csv(
        output / "weather_paired.csv", index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    parser.add_argument("--cache", type=Path, default=WORK_DIR)
    parser.add_argument("--no-sequence", action="store_true", help="skip the GRU model")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)

    frame, audit, repaired = load_frame(args.root)
    features, sequence, target, anchor, end = build_windows(frame, WINDOW)

    # Windows that would read a repaired stretch are dropped: interpolation
    # across the 34-step CO2 outage is a fill, not an observation.
    contaminated = set()
    for position in frame.index.get_indexer(repaired):
        contaminated.update(range(position - 1, position + WINDOW))
    keep = np.array([value not in contaminated for value in end])
    features, sequence = features[keep].reset_index(drop=True), sequence[keep]
    target, anchor, end = target[keep], anchor[keep], end[keep]
    complete = features.notna().all(axis=1).values
    features, sequence = features[complete].reset_index(drop=True), sequence[complete]
    target, anchor, end = target[complete], anchor[complete], end[complete]

    n_steps = len(frame)
    first = int(n_steps * TRAIN_FRACTION)
    second = int(n_steps * (TRAIN_FRACTION + VALID_FRACTION))
    stamp = end + 1  # split by forecast time
    train, valid, test = stamp < first, (stamp >= first) & (stamp < second), stamp >= second
    matrix = features.values.astype(np.float64)
    audit["windows"] = {"train": int(train.sum()), "valid": int(valid.sum()), "test": int(test.sum())}
    audit["features"] = int(matrix.shape[1])

    predictions = {"Persistence": anchor.copy()}
    seconds = {}

    start = time.time()
    scaler = StandardScaler().fit(matrix[train])
    ridge = Ridge(alpha=1.0).fit(scaler.transform(matrix[train]), (target - anchor)[train])
    predictions["Ridge"] = ridge.predict(scaler.transform(matrix)) + anchor
    seconds["Ridge"] = round(time.time() - start, 1)

    start = time.time()
    # Disjoint chronological holdout inside training. Refit at the stopping round.
    boundary = stamp[train][int(train.sum() * 0.9)]
    inner_fit = train & (stamp < boundary - WINDOW)
    inner_val = train & (stamp >= boundary)
    assert stamp[inner_fit].max() < stamp[inner_val].min() - WINDOW
    params = dict(loss="squared_error", learning_rate=0.05, max_leaf_nodes=63,
                  min_samples_leaf=20, random_state=SEED)
    increment = target - anchor
    pilot = HistGradientBoostingRegressor(
        **params, max_iter=1500, early_stopping=True, n_iter_no_change=40,
    ).fit(matrix[inner_fit], increment[inner_fit],
          X_val=matrix[inner_val], y_val=increment[inner_val])
    audit["boosting"] = dict(fit=int(inner_fit.sum()), validation=int(inner_val.sum()),
                             rounds=int(pilot.n_iter_))
    boosted = HistGradientBoostingRegressor(
        **params, max_iter=pilot.n_iter_, early_stopping=False,
    ).fit(matrix[train], increment[train])
    predictions["Gradient boosting"] = boosted.predict(matrix) + anchor
    seconds["Gradient boosting"] = round(time.time() - start, 1)

    start = time.time()
    forest = forest_model().fit(matrix[train], (target - anchor)[train])
    predictions["Extra trees"] = forest.predict(matrix) + anchor
    seconds["Extra trees"] = round(time.time() - start, 1)

    if not args.no_sequence:
        try:
            start = time.time()
            sequence_prediction, trace, valid_loss = train_sequence_model(
                sequence, target, anchor, train, valid, hidden=64
            )
            predictions["GRU"] = sequence_prediction
            seconds["GRU"] = round(time.time() - start, 1)
            audit["gru"] = {"epochs": len(trace), "validation_rmse": float(np.sqrt(valid_loss))}
        except ImportError:
            audit["gru"] = "PyTorch not installed, sequence model skipped"

    average_members = ["Ridge", "Gradient boosting", "Extra trees", "GRU"]
    if all(name in predictions for name in average_members):
        predictions["Equal-weight ensemble"] = equal_weight_ensemble(
            [predictions[name] for name in average_members], anchor)

    # Lock the primary choice before evaluating any test errors or ablations.
    validation = {name: float(np.sqrt(mean_squared_error(target[valid], pred[valid])))
                  for name, pred in predictions.items()}
    best = min(validation, key=validation.get)
    rows = []
    for name, prediction in predictions.items():
        error = target[test] - prediction[test]
        absolute = np.abs(error)
        cut = np.quantile(absolute, 0.99)
        rows.append((
            name,
            float(np.sqrt(np.mean(error ** 2))),
            float(mean_absolute_error(target[test], prediction[test])),
            float(np.mean(absolute / target[test]) * 100),
            float(r2_score(target[test], prediction[test])),
            float(np.max(absolute)),
            float(np.sqrt(np.mean(error[absolute < cut] ** 2))),
            seconds.get(name, 0.0),
            validation[name],
        ))

    ablation(features, matrix, stamp, target, anchor, train, valid, test, predictions, args.output)
    checks = temporal_checks(matrix, stamp, target, anchor, n_steps, test, best, predictions[best])
    checks.to_csv(args.output / "weather_temporal.csv", index=False, encoding="utf-8-sig")
    rows.sort(key=lambda entry: entry[8])

    with (args.output / "weather_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "RMSE", "MAE", "MAPE", "R2", "MaxAbsError",
                         "RMSE_excl_top1", "seconds", "RMSE_valid"])
        writer.writerows(rows)

    with (args.output / "weather_predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp", "observed", "persistence", "selected", "split"])
        for index in np.argsort(end):
            label = "train" if train[index] else ("valid" if valid[index] else "test")
            writer.writerow([
                frame.index[end[index] + 1].strftime("%Y-%m-%d %H:%M"),
                f"{target[index]:.2f}", f"{anchor[index]:.2f}",
                f"{predictions[best][index]:.2f}", label,
            ])

    np.savez_compressed(
        args.cache / "weather_predictions.npz",
        end=end, target=target, anchor=anchor, train=train, valid=valid, test=test,
        **{name.replace(" ", "_"): value for name, value in predictions.items()},
    )

    # Where the remaining error comes from: the one-step increment is heavy
    # tailed, so a handful of events dominate the squared error, and a large
    # share of its variance is not explained by any observable in the window.
    increment = target - anchor
    tod = (frame.index.hour * 6 + frame.index.minute // 10).values[end]
    table = pd.DataFrame({"increment": increment, "tod": tod})
    mean_by_tod = table[train].groupby("tod")["increment"].mean()
    floor = increment[test] - table.loc[test, "tod"].map(mean_by_tod).values
    squared = (target[test] - predictions[best][test]) ** 2
    top = max(1, int(round(0.01 * len(squared))))
    analysis = {
        "increment_quantiles": {str(q): float(np.quantile(increment[test], q))
                                for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)},
        "increment_std": float(increment[test].std()),
        "top1pct_squared_error_share": float(np.sort(squared)[::-1][:top].sum() / squared.sum()),
        "time_of_day_baseline_rmse": float(np.sqrt(np.mean(floor ** 2))),
        "persistence_rmse": float(np.sqrt(np.mean((target[test] - anchor[test]) ** 2))),
    }
    summary = {
        "audit": audit,
        "config": {"window": WINDOW, "target": TARGET, "seed": SEED,
                   "split": {"train": TRAIN_FRACTION, "valid": VALID_FRACTION}},
        "validation_rmse": validation,
        "test": {row[0]: {"RMSE": row[1], "MAE": row[2], "MAPE": row[3], "R2": row[4]} for row in rows},
        "analysis": analysis,
        "selected": best,
    }
    (args.output / "weather_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary["test"], indent=2, ensure_ascii=False))
    print("selected:", best)


if __name__ == "__main__":
    main()
