import pandas as pd
import numpy as np

train = pd.read_csv("../data/train_test.csv", parse_dates=["date"])
val = pd.read_csv("../data/validation.csv", parse_dates=["date"])

print(train.shape, val.shape)
print(train["date"].min(), train["date"].max())
print(val["date"].min(), val["date"].max())
train.head()

print(train.isna().sum())
print(train["weight"].describe())
print("negative weights:", (train["weight"] < 0).sum())
print(train["equipment"].value_counts())

train["rpm"] = train["posted_rate"] / train["distance"]
print(train["rpm"].describe(percentiles=[.01, .5, .99]))
train.groupby("equipment")["rpm"].median()

train["month"] = train["date"].dt.to_period("M")
for m, g in train.groupby("month"):
    print(m, round(g["quote_signal"].corr(g["rpm"], method="spearman"), 2))

    print(train.groupby("month")[["market_index", "rpm"]].median())
print(val.groupby(val["date"].dt.to_period("M"))["market_index"].median())

cities_train = set(train["pickup"]) | set(train["delivery"])
cities_val = set(val["pickup"]) | set(val["delivery"])
print("unseen cities:", cities_val - cities_train)

train["rpm_hi"] = train["rpm"] > 4
print(train["rpm_hi"].sum())
print(train[train["rpm_hi"]][["distance", "equipment", "posted_rate", "rpm"]].head(10))

def mae(a, p):  return np.mean(np.abs(a - p))
def mape(a, p): return np.mean(np.abs(a - p) / a) * 100

folds = [
    ("2025-06-30", "2025-07-01", "2025-08-31"),
    ("2025-07-31", "2025-08-01", "2025-09-30"),
    ("2025-08-31", "2025-09-01", "2025-10-31"),
]

for train_end, test_start, test_end in folds:
    tr = train[train["date"] <= train_end]
    te = train[(train["date"] >= test_start) & (train["date"] <= test_end)]
    med = tr.groupby("equipment")["rpm"].median()
    pred = te["equipment"].map(med) * te["distance"]
    print(test_start[:7], "MAE", round(mae(te["posted_rate"], pred), 1),
          "MAPE", round(mape(te["posted_rate"], pred), 1))


import lightgbm as lgb

FEATURES = ["distance", "weight", "market_index", "equipment",
            "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "dow"]

def prepare(df, w_med):
    X = df.copy()
    X["weight"] = X["weight"].abs().fillna(w_med)
    X["dow"] = X["date"].dt.dayofweek
    X["equipment"] = pd.Categorical(X["equipment"],
                     categories=["Dry Van", "Reefer", "Flatbed"])
    return X

def fit_predict(tr, te):
    w_med = tr["weight"].abs().median()
    tr = tr[(tr["rpm"] > 1.2) & (tr["rpm"] < 4)]       # training rows only
    Xtr, Xte = prepare(tr, w_med), prepare(te, w_med)
    mi_by_date = pd.concat([Xtr, Xte]).groupby("date")["market_index"].median()
    for X in (Xtr, Xte):
        X["market_index"] = X["market_index"].fillna(X["date"].map(mi_by_date))
    m = lgb.LGBMRegressor(objective="huber", n_estimators=400,
                          learning_rate=0.05, num_leaves=31, verbose=-1)
    m.fit(Xtr[FEATURES], tr["rpm"])
    return m.predict(Xte[FEATURES]) * te["distance"].values

for train_end, test_start, test_end in folds:
    tr = train[train["date"] <= train_end]
    te = train[(train["date"] >= test_start) & (train["date"] <= test_end)]
    pred = fit_predict(tr, te)
    print(test_start[:7], "MAE", round(mae(te["posted_rate"], pred), 1),
          "MAPE", round(mape(te["posted_rate"], pred), 1))

    print(train.groupby("date")["market_index"].nunique().describe())

rows = []
for train_end, test_start, test_end in folds:
    tr = train[train["date"] <= train_end]
    te = train[(train["date"] >= test_start) & (train["date"] <= test_end)].copy()
    te["pred"] = fit_predict(tr, te)
    te["fold"] = test_start[:7]
    rows.append(te)
res = pd.concat(rows)
res["clean"] = (res["rpm"] > 1.2) & (res["rpm"] < 4)

print("MAE all vs clean rows:")
print(res.groupby("fold").apply(lambda g: pd.Series({
    "all": mae(g["posted_rate"], g["pred"]),
    "clean": mae(g.loc[g.clean, "posted_rate"], g.loc[g.clean, "pred"]),
    "share_extreme": 1 - g["clean"].mean()})).round(3))

print(res.groupby(["fold", "equipment"]).apply(
    lambda g: mape(g["posted_rate"], g["pred"])).unstack().round(1))

final = train[train["date"] <= "2025-08-31"]
w = final["weight"].abs().median()
tr_ = prepare(final[(final.rpm > 1.2) & (final.rpm < 4)], w)
m = lgb.LGBMRegressor(objective="huber", n_estimators=400, learning_rate=0.05, verbose=-1)
m.fit(tr_[FEATURES], tr_["rpm"])
print(pd.Series(m.feature_importances_, FEATURES).sort_values(ascending=False))

def fit_predict2(tr, te, feats, halflife=None):
    w_med = tr["weight"].abs().median()
    tr = tr[(tr["rpm"] > 1.2) & (tr["rpm"] < 4)]
    Xtr, Xte = prepare(tr, w_med), prepare(te, w_med)
    mi = pd.concat([Xtr, Xte]).groupby("date")["market_index"].median()
    for X in (Xtr, Xte):
        X["market_index"] = X["market_index"].fillna(X["date"].map(mi))
    sw = None
    if halflife:
        age = (Xtr["date"].max() - Xtr["date"]).dt.days
        sw = 0.5 ** (age / halflife)
    m = lgb.LGBMRegressor(objective="huber", n_estimators=400,
                          learning_rate=0.05, verbose=-1)
    m.fit(Xtr[feats], tr["rpm"], sample_weight=sw)
    return m.predict(Xte[feats]) * te["distance"].values

def prepare(df, w_med):
    X = df.copy()
    X["weight"] = X["weight"].abs().fillna(w_med)
    X["dow"] = X["date"].dt.day_of_week
    X["equipment"] = pd.Categorical(X["equipment"], categories=["Dry Van", "Reefer", "Flatbed"])
    return X

base = ["distance", "market_index", "equipment",
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
configs = {
    "all features":       (base + ["weight", "dow"], None),
    "drop dow":           (base + ["weight"], None),
    "drop dow + weight":  (base, None),
    "drop dow, recency 60d":  (base + ["weight"], 60),
    "drop dow, recency 30d":  (base + ["weight"], 30),
}
for name, (feats, hl) in configs.items():
    a, c = [], []
    for train_end, s, e in folds:
        tr = train[train["date"] <= train_end]
        te = train[(train["date"] >= s) & (train["date"] <= e)]
        p = fit_predict2(tr, te, feats, hl)
        ok = ((te["rpm"] > 1.2) & (te["rpm"] < 4)).values
        a.append(mae(te["posted_rate"].values, p))
        c.append(mae(te["posted_rate"].values[ok], p[ok]))
    print(f"{name:26s} MAE all {np.mean(a):6.1f}   clean {np.mean(c):6.1f}")

    feats = base + ["weight"]
for hl in [7, 14, 21, 30, 45]:
    a, c = [], []
    for train_end, s, e in folds:
        tr = train[train["date"] <= train_end]
        te = train[(train["date"] >= s) & (train["date"] <= e)]
        p = fit_predict2(tr, te, feats, hl)
        ok = ((te["rpm"] > 1.2) & (te["rpm"] < 4)).values
        a.append(mae(te["posted_rate"].values, p))
        c.append(mae(te["posted_rate"].values[ok], p[ok]))
    print(f"half-life {hl:3d}d   MAE all {np.mean(a):6.1f}   clean {np.mean(c):6.1f}")