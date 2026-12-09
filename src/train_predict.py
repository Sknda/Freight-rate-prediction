"""Freight rate prediction: rolling validation, final training and prediction.

Usage (from the repo root):
    python src/train_predict.py            # rolling validation + final predictions
    python src/train_predict.py --skip-cv  # final predictions only

Outputs:
    validation_predictions.csv        (load_id, predicted_rate) for data/validation.csv
    data/december_chart_inputs.csv    predicted_rate column filled in (read by score.py)
    outputs/cv_results.csv            rolling validation metrics
"""
from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"

EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]
# quote_signal is deliberately excluded: its relationship with the rate flips sign
# from month to month (see README). Month/date are excluded too: trees cannot
# extrapolate to unseen months.
FEATURES = [
    "distance", "weight", "market_index", "equipment",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
]
HALF_LIFE_DAYS = 14          # chosen by rolling validation (7/14/21/30/45 tried)
RPM_RANGE = (1.2, 4.0)       # rate-per-mile range kept for TRAINING rows only
SEED = 42

# (train through, test from, test to): train only on the past, test on the next 2 months
FOLDS = [
    ("2025-06-30", "2025-07-01", "2025-08-31"),
    ("2025-07-31", "2025-08-01", "2025-09-30"),
    ("2025-08-31", "2025-09-01", "2025-10-31"),
]


# ----------------------------------------------------------------------------- data
def load_train() -> pd.DataFrame:
    df = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    df["rpm"] = df["posted_rate"] / df["distance"]  # rate per mile = modelling target
    return df


def prepare(df: pd.DataFrame, weight_median: float) -> pd.DataFrame:
    """Row-level cleaning. weight_median must come from the TRAINING data only."""
    X = df.copy()
    X["weight"] = X["weight"].abs().fillna(weight_median)  # negative weights = sign errors
    X["equipment"] = pd.Categorical(X["equipment"], categories=EQUIPMENT)
    return X


def fill_market_index(frames: list[pd.DataFrame]) -> None:
    """market_index is essentially one value per day (about 98% of its variance is
    between days), so a missing value is filled with that day's median. Only
    features are used here, never the target, so this does not leak."""
    daily = pd.concat(frames).groupby("date")["market_index"].median()
    for f in frames:
        f["market_index"] = f["market_index"].fillna(f["date"].map(daily))


def recency_weights(dates: pd.Series, half_life: float) -> np.ndarray:
    age_days = (dates.max() - dates).dt.days.to_numpy()
    return 0.5 ** (age_days / half_life)


# ----------------------------------------------------------------------------- model
def fit_predict(train: pd.DataFrame, target: pd.DataFrame) -> np.ndarray:
    """Fit on `train`, return predicted dollar rates for `target`."""
    w_med = train["weight"].abs().median()
    keep = train["rpm"].between(*RPM_RANGE)  # drop extreme rates from training only
    tr = prepare(train[keep], w_med)
    te = prepare(target, w_med)
    fill_market_index([tr, te])

    model = lgb.LGBMRegressor(
        objective="huber", n_estimators=400, learning_rate=0.05,
        num_leaves=31, random_state=SEED, verbose=-1,
    )
    model.fit(tr[FEATURES], tr["rpm"], sample_weight=recency_weights(tr["date"], HALF_LIFE_DAYS))
    rate = model.predict(te[FEATURES]) * te["distance"].to_numpy()
    return np.clip(rate, 1.0, None)  # the scorer rejects non-positive predictions


def mae(actual, pred) -> float:
    return float(np.mean(np.abs(actual - pred)))


def mape(actual, pred) -> float:
    return float(np.mean(np.abs(actual - pred) / actual) * 100)


def rolling_validation(train: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for train_end, start, end in FOLDS:
        tr = train[train["date"] <= train_end]
        te = train[(train["date"] >= start) & (train["date"] <= end)]
        y = te["posted_rate"].to_numpy()
        clean = te["rpm"].between(*RPM_RANGE).to_numpy()

        base_rpm = tr.groupby("equipment")["rpm"].median()
        base = (te["equipment"].map(base_rpm) * te["distance"]).to_numpy()
        model = fit_predict(tr, te)

        for name, p in (("baseline", base), ("lightgbm", model)):
            rows.append({
                "test_period": f"{start[:7]}..{end[:7]}", "model": name,
                "MAE_all": mae(y, p), "MAE_clean": mae(y[clean], p[clean]),
                "MAPE_all": mape(y, p), "MAPE_clean": mape(y[clean], p[clean]),
            })
    res = pd.DataFrame(rows)
    mean = res.groupby("model", as_index=False).mean(numeric_only=True)
    mean.insert(0, "test_period", "MEAN")
    return pd.concat([res, mean], ignore_index=True).round(2)


# ----------------------------------------------------------------------------- final
def predict_validation(train: pd.DataFrame) -> pd.DataFrame:
    val = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    out = pd.DataFrame({"load_id": val["load_id"],
                        "predicted_rate": fit_predict(train, val).round(2)})
    assert set(out["load_id"]) == set(template["load_id"]) and len(out) == len(template)
    return out.set_index("load_id").loc[template["load_id"]].reset_index()


def predict_december(train: pd.DataFrame) -> pd.DataFrame:
    """December chart: one fixed load, only the date changes.

    The input file has no coordinates or market_index, so coordinates come from a
    city lookup (each city has exactly one coordinate pair in the data) and
    market_index is that day's median over the December rows of validation.csv."""
    val = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    dec = pd.read_csv(DATA / "december_chart_inputs.csv")  # kept as-is for writing back
    d = dec.assign(date=pd.to_datetime(dec["date"]))

    pick = pd.concat([train, val]).groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
    deliv = pd.concat([train, val]).groupby("delivery")[["delivery_lat", "delivery_lon"]].first()
    d = d.join(pick, on="pickup").join(deliv, on="delivery")
    daily_mi = val.groupby("date")["market_index"].median()
    d["market_index"] = d["date"].map(daily_mi)
    assert d[["pickup_lat", "delivery_lat", "market_index"]].notna().all().all()

    dec["predicted_rate"] = fit_predict(train, d).round(2)
    return dec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-cv", action="store_true")
    args = parser.parse_args()

    train = load_train()
    OUT.mkdir(exist_ok=True)

    if not args.skip_cv:
        cv = rolling_validation(train)
        cv.to_csv(OUT / "cv_results.csv", index=False)
        print(cv.to_string(index=False))

    preds = predict_validation(train)
    preds.to_csv(ROOT / "validation_predictions.csv", index=False)
    print(f"\nWrote validation_predictions.csv ({len(preds):,} rows)")

    dec = predict_december(train)
    dec.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print("Filled data/december_chart_inputs.csv")
    print(dec[["date", "predicted_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
