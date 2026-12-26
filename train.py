"""Train, calibrate, evaluate and export the model. Run: python train.py"""
import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import scoring

ROOT = Path(__file__).parent
CSV = ROOT / "data" / "accepted_2007_to_2018Q4.csv"
OUT = ROOT / "artifacts" / "model.json"

# Only fields known at application time. No grade / int_rate / installment (LC's own
# risk pricing), no payment history, no geography (fair-lending proxy).
# mort_acc is out: not recorded for early vintages, so its absence only encodes the year.
NUMERIC = [
    "loan_amnt", "annual_inc", "loan_to_income", "dti", "fico_range_low", "emp_length",
    "credit_history_years", "delinq_2yrs", "inq_last_6mths", "open_acc", "total_acc",
    "pub_rec", "pub_rec_bankruptcies", "revol_bal", "revol_util",
]
CATEGORICAL = ["home_ownership", "purpose"]
FEATURES = NUMERIC + CATEGORICAL

# Time-based split on issue date. 36-month loans up to 2015 have run their full term.
SPLITS = {
    "train": ("2010-01-01", "2013-12-31"),
    "early_stop": ("2014-01-01", "2014-06-30"),
    "calibrate": ("2014-07-01", "2014-12-31"),
    "test": ("2015-01-01", "2015-12-31"),
}
# Outcomes known on 1 Jan 2015: only 36-month loans issued up to Dec 2011 had run their term.
STRICT = {
    "train": ("2010-01-01", "2011-03-31"),
    "early_stop": ("2011-04-01", "2011-06-30"),
    "calibrate": ("2011-07-01", "2011-12-31"),
}
BAD = {"Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"}
GOOD = {"Fully Paid", "Does not meet the credit policy. Status:Fully Paid"}


def load():
    derived = {"loan_to_income", "credit_history_years"}
    raw_cols = [c for c in FEATURES if c not in derived]
    raw_cols += ["term", "issue_d", "earliest_cr_line", "loan_status", "int_rate"]
    parts = []
    for chunk in pd.read_csv(CSV, usecols=raw_cols, chunksize=200_000, low_memory=False):
        parts.append(chunk[chunk["term"].astype(str).str.strip() == "36 months"])
    df = pd.concat(parts, ignore_index=True)

    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    earliest = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y")
    df["credit_history_years"] = (df["issue_d"] - earliest).dt.days / 365.25
    emp = df["emp_length"].str.replace("< 1", "0").str.extract(r"(\d+)")[0]
    df["emp_length"] = emp.astype(float)
    df["loan_to_income"] = df["loan_amnt"] / df["annual_inc"].clip(lower=1)
    df["home_ownership"] = df["home_ownership"].where(
        df["home_ownership"].isin(["MORTGAGE", "RENT", "OWN"]), "OTHER")
    df = df[df["issue_d"] >= SPLITS["train"][0]].dropna(subset=["annual_inc", "loan_amnt"])
    df["target"] = np.where(df["loan_status"].isin(BAD), 1.0,
                            np.where(df["loan_status"].isin(GOOD), 0.0, np.nan))
    return df.sort_values("issue_d").reset_index(drop=True)


def window(df, name, splits=SPLITS):
    start, end = splits[name]
    return df[df["issue_d"].between(start, end) & df["target"].notna()]


def platt(raw, y):
    lr = LogisticRegression(C=1e10, max_iter=1000).fit(raw.reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def calibrated(raw, ab):
    return 1 / (1 + np.exp(-(ab[0] * raw + ab[1])))


def reliability(y, p, bins=10):
    order = np.argsort(p)
    return [{"predicted": float(p[i].mean()), "observed": float(y[i].mean()), "n": int(len(i))}
            for i in np.array_split(order, bins)]


def metrics(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    rel = reliability(y, p)
    return {
        "auc": roc_auc_score(y, p),
        "ks": float(np.max(tpr - fpr)),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, p),
        "ece": sum(abs(b["predicted"] - b["observed"]) * b["n"] for b in rel) / len(y),
        "mean_predicted": float(p.mean()),
        "default_rate": float(y.mean()),
    }


def fit(X, y):
    """LightGBM and the logistic baseline, both Platt-calibrated on the calibration window."""
    # LightGBM. No class re-weighting: it would distort the probabilities.
    booster = lgb.train(
        {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.03,
         "num_leaves": 15, "min_data_in_leaf": 500, "feature_fraction": 0.8,
         "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0,
         "seed": 42, "deterministic": True, "verbosity": -1},
        lgb.Dataset(X["train"], y["train"], categorical_feature=CATEGORICAL),
        num_boost_round=2000,
        valid_sets=[lgb.Dataset(X["early_stop"], y["early_stop"], categorical_feature=CATEGORICAL)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    n_trees = booster.best_iteration
    raw = {k: booster.predict(v, raw_score=True, num_iteration=n_trees) for k, v in X.items()}
    ab = platt(raw["calibrate"], y["calibrate"])

    # Logistic regression baseline, same split and same calibration step.
    logit = make_pipeline(
        ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler()), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]),
        LogisticRegression(max_iter=2000),
    ).fit(X["train"], y["train"])
    base_ab = platt(logit.decision_function(X["calibrate"]), y["calibrate"])
    return booster, n_trees, raw, ab, logit, base_ab


def auc_intervals(y, scores, n=200):
    """95% bootstrap intervals for each model's AUC, and for LightGBM minus logistic (paired)."""
    rng = np.random.default_rng(42)
    draws = {k: [] for k in scores}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        for k, p in scores.items():
            draws[k].append(roc_auc_score(y[i], p[i]))
    draws["lightgbm_minus_logistic"] = np.subtract(draws["lightgbm"], draws["logistic"])
    return {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in draws.items()}


def drift_reference(train, scores):
    ref = {}
    columns = {f: train[f] for f in FEATURES} | {"score": pd.Series(scores)}
    for name, col in columns.items():
        if name in CATEGORICAL:
            n_bins = int(col.max()) + 1
            edges = [i + 0.5 for i in range(n_bins - 1)]
        else:
            edges = sorted(set(np.nanquantile(col, np.linspace(0.1, 0.9, 9)).tolist()))
            n_bins = len(edges) + 1
        ref[name] = {"edges": edges, "shares": scoring.shares(col.tolist(), edges, n_bins)}
    return ref


def main():
    df = load()
    categories = {c: sorted(window(df, "train")[c].dropna().unique().tolist()) for c in CATEGORICAL}
    for c, values in categories.items():
        df[c] = df[c].map({v: i for i, v in enumerate(values)})
    df = df.dropna(subset=CATEGORICAL)  # categories never seen in training

    parts = {name: window(df, name) for name in SPLITS}
    X = {k: v[FEATURES].astype(float) for k, v in parts.items()}
    y = {k: v["target"].to_numpy() for k, v in parts.items()}
    for k, v in parts.items():
        print(f"{k:11s} {len(v):>8,} loans  default rate {y[k].mean():.3f}")

    booster, n_trees, raw, ab, logit, base_ab = fit(X, y)

    p_test = calibrated(raw["test"], ab)
    results = {
        "lightgbm": metrics(y["test"], p_test),
        "lightgbm_uncalibrated": metrics(y["test"], calibrated(raw["test"], (1.0, 0.0))),
        "logistic": metrics(y["test"], calibrated(logit.decision_function(X["test"]), base_ab)),
    }
    # Strict run: fit only on outcomes that existed when the 2015 loans were issued.
    sparts = {k: window(df, k, STRICT) for k in STRICT}
    sX = {k: v[FEATURES].astype(float) for k, v in sparts.items()} | {"test": X["test"]}
    sy = {k: v["target"].to_numpy() for k, v in sparts.items()}
    _, _, sraw, sab, slogit, sbase_ab = fit(sX, sy)
    strict_p = calibrated(sraw["test"], sab)
    strict_base = calibrated(slogit.decision_function(X["test"]), sbase_ab)
    strict = {"loans": {k: len(v) for k, v in sparts.items()},
              "lightgbm": metrics(y["test"], strict_p), "logistic": metrics(y["test"], strict_base)}
    intervals = auc_intervals(y["test"], {
        "lightgbm": p_test,
        "logistic": calibrated(logit.decision_function(X["test"]), base_ab),
        "strict_lightgbm": strict_p,
        "strict_logistic": strict_base,
    })
    print("strict", strict["loans"])
    for k in ("lightgbm", "logistic"):
        print(f"strict {k:15s}", "  ".join(f"{n}={v:.4f}" for n, v in strict[k].items()))
    print("95% AUC intervals", {k: [round(x, 4) for x in v] for k, v in intervals.items()})

    rate = parts["test"]["int_rate"].to_numpy()
    lc_auc = roc_auc_score(y["test"], rate)
    for name, m in results.items():
        print(f"{name:22s}", "  ".join(f"{k}={v:.4f}" for k, v in m.items()))
    print(f"benchmark: LendingClub interest rate alone, test AUC={lc_auc:.4f}")

    trees = [t["tree_structure"] for t in booster.dump_model(num_iteration=n_trees)["tree_info"]]

    # The server scores with scoring.py, so prove it matches LightGBM exactly.
    sample = X["test"].sample(100, random_state=0)
    contrib = booster.predict(sample, pred_contrib=True, num_iteration=n_trees)
    for row, expected in zip(sample.to_numpy(), contrib):
        x = [None if math.isnan(v) else v for v in row]
        phi, base = scoring.shap_values(trees, x)
        assert np.allclose(phi + [base], expected, atol=1e-6), "SHAP mismatch"
        assert abs(scoring.raw_score(trees, x) - expected.sum()) < 1e-6, "score mismatch"
    print("parity with LightGBM: ok (100 rows)")

    everything = booster.predict(df[FEATURES].astype(float), raw_score=True, num_iteration=n_trees)
    df["score"] = calibrated(everything, ab)
    ref = drift_reference(parts["train"], calibrated(raw["train"], ab))

    # Quarterly monitoring over all applications; outcomes only where loans have matured.
    monitoring = []
    recent = df[df["issue_d"] >= "2014-01-01"]
    for quarter, g in recent.groupby(recent["issue_d"].dt.to_period("Q")):
        values = {k: scoring.psi(r["shares"], scoring.shares(g[k].tolist(), r["edges"], len(r["shares"]) - 1))
                  for k, r in ref.items()}
        row = {"quarter": str(quarter), "n": len(g), "psi": values,
               "mean_predicted": float(g["score"].mean())}
        if quarter.year <= 2015:
            done = g[g["target"].notna()]
            row["default_rate"] = float(done["target"].mean())
            row["auc"] = float(roc_auc_score(done["target"], done["score"]))
        monitoring.append(row)

    test_contrib = booster.predict(X["test"].sample(20_000, random_state=0),
                                   pred_contrib=True, num_iteration=n_trees)[:, :-1]
    importance = dict(zip(FEATURES, (np.abs(test_contrib).mean(axis=0) * ab[0]).tolist()))

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({
        "features": FEATURES,
        "categories": categories,
        "platt": {"a": ab[0], "b": ab[1]},
        "trees": trees,
        # Inputs that were essentially never missing in training: the trees have no learned
        # direction for a blank (LightGBM would read it as 0), so the API uses the median.
        "fill": {f: float(parts["train"][f].median()) for f in NUMERIC if f != "loan_to_income"  # derived, never blank
                 if parts["train"][f].isna().mean() < 0.001},
        "score_quantiles": np.quantile(p_test, np.linspace(0, 1, 101)).tolist(),
        "drift_reference": ref,
        "report": {
            "splits": {k: {"from": s, "to": e, "n": len(parts[k]), "default_rate": float(y[k].mean())}
                       for k, (s, e) in SPLITS.items()},
            "metrics": results,
            "strict": strict,
            "auc_ci": intervals,
            "lc_int_rate_auc": lc_auc,
            "reliability": reliability(y["test"], p_test),
            "importance": importance,
            "monitoring": monitoring,
        },
    }, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB, {n_trees} trees)")


if __name__ == "__main__":
    main()
