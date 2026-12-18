"""Reproduce the development-only Numerai Classic walk-forward comparison."""

import argparse
import json
from pathlib import Path

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

KEY = ["date", "numerai_ticker"]
TARGET = "target_jupiter_60"
MODELS = ["EXP-001", "EXP-002"]
VALIDATION_START = pd.Timestamp("2019-01-04")
# Jupiter 60D2L, typical two-day processing lag, plus one extra weekday week.
AVAILABILITY_LAG = pd.offsets.BDay(60 + 2 + 2 + 5)
SEED = 20261217
RIDGE_PARAMS = {"alpha": 100.0, "solver": "cholesky", "fit_intercept": True}
LIGHTGBM_PARAMS = {
    "n_estimators": 100, "learning_rate": 0.05, "max_depth": 5,
    "num_leaves": 24, "min_child_samples": 512, "max_bin": 5,
    "colsample_bytree": 0.5, "random_state": SEED, "deterministic": True,
    "force_col_wise": True, "n_jobs": 4, "verbosity": -1,
}


def load_window(path, features, start, end, extra_targets=()):
    filters = [("date", "<", end.date().isoformat())]
    if start is not None:
        filters.append(("date", ">=", start.date().isoformat()))
    frame = pd.read_parquet(
        path, columns=[*KEY, TARGET, *extra_targets, *features], filters=filters, dtype_backend="pyarrow"
    )
    frame = frame.sort_values(KEY, ignore_index=True)
    if frame.empty or frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError(f"Missing or duplicated stock-date observations in {path}")
    dates = pd.to_datetime(frame["date"])
    if dates.max() >= end or (start is not None and dates.min() < start):
        raise ValueError("Unexpected dates outside the requested window")
    labeled = np.isfinite(frame[TARGET].to_numpy(dtype=np.float64, na_value=np.nan))
    if not labeled.any():
        raise ValueError(f"No finite targets in {path}")
    return frame.loc[labeled].reset_index(drop=True), dates.loc[labeled].reset_index(drop=True)


DEVELOPMENT_END = min(pd.Timestamp("2025-10-01"), pd.Timestamp("2026-01-01") - AVAILABILITY_LAG)


def numeric_small_features(metadata, schemas):
    """Select the official small set's numeric columns in metadata order."""
    features = []
    for name in metadata["feature_sets"]["small"]:
        types = [schema.field(name).type for schema in schemas]
        if types[0] != types[1]:
            raise ValueError(f"Train and validation disagree on the type of {name}: {types}")
        if pa.types.is_integer(types[0]) or pa.types.is_floating(types[0]):
            features.append(name)
    if not features:
        raise ValueError("The official small set has no numeric columns")
    return features



def numerai_corr(predictions, target):
    """Compute Numerai's documented CORR for a single cross-section."""
    if len(target) < 2 or not np.isfinite(predictions).all() or not np.isfinite(target).all():
        raise ValueError("CORR requires at least two finite prediction-target pairs")
    gaussian = ndtri((rankdata(predictions, method="average") - 0.5) / len(predictions))
    centered = target - target.mean()
    pred_tails = np.sign(gaussian) * np.abs(gaussian) ** 1.5
    target_tails = np.sign(centered) * np.abs(centered) ** 1.5
    if np.ptp(pred_tails) == 0 or np.ptp(target_tails) == 0:
        raise ValueError("CORR is undefined on a constant cross-section")
    return float(np.corrcoef(pred_tails, target_tails)[0, 1])



def corr_by_date(dates, predictions, target):
    frame = pd.DataFrame({"date": dates, "prediction": predictions, "target": target})
    return pd.Series({
        date: numerai_corr(group["prediction"].to_numpy(), group["target"].to_numpy())
        for date, group in frame.groupby("date", sort=True)
    }, name="corr")


def mean_block_interval(values, block_length, seed, draws=4000):
    """Percentile interval from a circular moving-block bootstrap."""
    values = np.asarray(values)
    if not 1 <= block_length < len(values):
        raise ValueError("Block length must be positive and shorter than the series")
    rng = np.random.default_rng(seed)
    block_count = (len(values) + block_length - 1) // block_length
    starts = rng.integers(0, len(values), size=(draws, block_count, 1))
    indices = ((starts + np.arange(block_length)) % len(values)).reshape(draws, -1)
    means = values[indices[:, :len(values)]].mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()



def predict(train, observations, features):
    x_train = train[features].to_numpy(dtype=np.float32)
    x_eval = observations[features].to_numpy(dtype=np.float32)
    if not np.isfinite(x_train).all() or not np.isfinite(x_eval).all():
        raise ValueError("Expected finite binned feature values")
    target = train[TARGET].to_numpy(dtype=np.float64)
    predictions = observations[KEY].copy()
    ridge = Ridge(**RIDGE_PARAMS).fit(x_train, target)
    lgbm = LGBMRegressor(**LIGHTGBM_PARAMS).fit(x_train, target, feature_name=features)
    predictions[MODELS[0]] = ridge.predict(x_eval)
    predictions[MODELS[1]] = lgbm.booster_.predict(x_eval, num_threads=4)
    return predictions



def describe(values):
    values = values.astype(float)
    values = values[np.isfinite(values)]
    std = float(values.std(ddof=1)) if len(values) > 1 else None
    mean = float(values.mean()) if len(values) else None
    return {
        "dates": len(values),
        "mean": mean,
        "sample_std": std,
        "score_sharpe": mean / std if std else None,
        "cumulative": float(values.sum()) if len(values) else None,
        "positive_date_fraction": float(values.gt(0).mean()) if len(values) else None,
    }



def fold_windows():
    starts = [VALIDATION_START, *pd.date_range("2020-01-01", DEVELOPMENT_END, freq="YS")]
    return [(start, end, start - AVAILABILITY_LAG)
            for start, end in zip(starts, [*starts[1:], DEVELOPMENT_END], strict=True)]


def development_inputs(data_dir):
    train_path, dev_path = (data_dir / name for name in ("train.parquet", "validation.parquet"))
    metadata = json.loads((data_dir / "features.json").read_text())
    features = numeric_small_features(metadata, [pq.read_schema(train_path), pq.read_schema(dev_path)])
    history, history_dates = load_window(train_path, features, None, DEVELOPMENT_END)
    dev, dev_dates = load_window(dev_path, features, VALIDATION_START, DEVELOPMENT_END)
    if history_dates.max() >= dev_dates.min():
        raise ValueError("Expected disjoint, chronologically ordered source files")
    return features, history, history_dates, dev, dev_dates


def development_folds(history, history_dates, dev, dev_dates):
    for start, end, cutoff in fold_windows():
        train = pd.concat([history.loc[history_dates < cutoff], dev.loc[dev_dates < cutoff]], ignore_index=True)
        dates = pd.to_datetime(train["date"])
        if train.empty or dates.max() + AVAILABILITY_LAG >= start:
            raise ValueError("Fold includes observations with unavailable training labels")
        frame = dev.loc[dev_dates.ge(start) & dev_dates.lt(end)].reset_index(drop=True)
        if frame.empty:
            raise ValueError(f"No validation rows for the fold starting {start.date()}")
        yield start, cutoff, train, dates, frame



def synthetic_inputs():
    rng = np.random.default_rng(SEED)
    features = [f"feature_{i}" for i in range(12)]
    dates = pd.date_range("2017-01-06", "2025-09-19", freq="4W-FRI")
    rows = 128
    x = rng.integers(0, 5, (len(dates) * rows, len(features)))
    frame = pd.DataFrame(x, columns=features)
    frame["date"] = dates.repeat(rows).strftime("%Y-%m-%d")
    frame["numerai_ticker"] = np.tile([f"SYN{i:02}" for i in range(rows)], len(dates))
    signal = x[:, 0] + 0.5 * x[:, 1] + rng.normal(0, 1, len(x))
    frame[TARGET] = np.digitize(signal, np.quantile(signal, [.2, .4, .6, .8])) / 4
    history = frame.loc[frame["date"] < "2019-01-04"].reset_index(drop=True)
    dev = frame.loc[frame["date"] >= "2019-01-04"].reset_index(drop=True)
    return features, history, pd.to_datetime(history["date"]), dev, pd.to_datetime(dev["date"])


def run(inputs, output, synthetic):
    features, history, history_dates, dev, dev_dates = inputs
    if not synthetic and len(features) != 100:
        raise ValueError("Expected 100 numeric Classic v6.0 small-set features")
    weekly, coverage = [], []
    for start, cutoff, train, dates, frame in development_folds(history, history_dates, dev, dev_dates):
        with threadpool_limits(limits=4):
            predictions = predict(train, frame.drop(columns=TARGET), features)
        validation_dates = pd.to_datetime(frame["date"])
        y = frame[TARGET].to_numpy(dtype=float)
        scores = pd.DataFrame({model: corr_by_date(validation_dates, predictions[model], y) for model in MODELS})
        scores["fold"] = start.year
        weekly.append(scores)
        coverage.append({"fold": start.year, "cutoff_exclusive": cutoff.date().isoformat(),
                         "last_training_date": dates.max().date().isoformat(), "training_rows": len(train),
                         "validation_rows": len(frame), "validation_dates": len(scores)})
    scores = pd.concat(weekly, verify_integrity=True)
    if not scores.index.equals(pd.DatetimeIndex(dev_dates.unique()).sort_values()):
        raise ValueError("Folds failed to cover the development calendar exactly once")
    scores = scores.rename(columns={"EXP-001": "ridge", "EXP-002": "lightgbm"})
    scores["lightgbm_minus_ridge"] = scores["lightgbm"] - scores["ridge"]
    report = {
        "source": "synthetic" if synthetic else "Classic v6.0 development",
        "features": len(features), "validation_rows": len(dev), "folds": len(coverage),
        "metrics": {key: describe(scores[key]) for key in ("ridge", "lightgbm", "lightgbm_minus_ridge")},
        "paired_exploratory_intervals": {
            str(n): mean_block_interval(scores["lightgbm_minus_ridge"], n, SEED) for n in (13, 26)
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    scores.to_csv(output / "corr-by-date.csv", index_label="date")
    pd.DataFrame(coverage).to_csv(output / "fold-coverage.csv", index=False)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="folder with official Classic v6.0 historical files")
    parser.add_argument("--output", type=Path, required=True, help="new folder for aggregate results")
    args = parser.parse_args()
    synthetic = args.data_dir is None
    run(synthetic_inputs() if synthetic else development_inputs(args.data_dir), args.output, synthetic)
