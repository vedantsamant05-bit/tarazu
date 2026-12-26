"""India model: L&T vehicle loans, target = first EMI missed. Run: python train_india.py

Data: data/india/train.zip (L&T Financial Services / Analytics Vidhya hackathon; licence unclear,
so the raw file is not committed). Only three months exist (Aug-Oct 2018).
"""
import json
import math
import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import scoring
from train import auc_intervals, calibrated, metrics, platt, reliability

ROOT = Path(__file__).parent
ZIP = ROOT / "data" / "india" / "train.zip"
OUT = ROOT / "artifacts" / "india.json"

# Known at disbursal. No IDs, pincode, state, branch, dealer or staff codes (location/fairness proxies).
RENAME = {
    "disbursed_amount": "loan_amount", "asset_cost": "asset_cost", "PERFORM_CNS.SCORE": "bureau_score",
    "PRI.NO.OF.ACCTS": "total_loans", "PRI.ACTIVE.ACCTS": "active_loans",
    "PRI.OVERDUE.ACCTS": "overdue_loans", "PRI.CURRENT.BALANCE": "outstanding",
    "PRIMARY.INSTAL.AMT": "monthly_emi", "NEW.ACCTS.IN.LAST.SIX.MONTHS": "new_loans_6m",
    "DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS": "delinquent_6m", "NO.OF_INQUIRIES": "inquiries",
}
FEATURES = [*RENAME.values(), "ltv", "age", "credit_history_years", "employment"]
SPLITS = {
    "train": ("2018-08-01", "2018-09-10"),
    "early_stop": ("2018-09-11", "2018-09-20"),
    "calibrate": ("2018-09-21", "2018-09-30"),
    "test": ("2018-10-01", "2018-10-31"),
}


def load():
    with zipfile.ZipFile(ZIP) as z, z.open("train.csv") as f:
        raw = pd.read_csv(f)
    df = raw.rename(columns=RENAME)
    df["date"] = pd.to_datetime(raw["DisbursalDate"], format="%d-%m-%y")
    born = pd.to_datetime(raw["Date.of.Birth"], format="%d-%m-%y")
    born = born.where(born < df["date"], born - pd.DateOffset(years=100))  # two-digit years
    df["age"] = (df["date"] - born).dt.days / 365.25
    history = raw["CREDIT.HISTORY.LENGTH"].str.extract(r"(\d+)yrs (\d+)mon").astype(float)
    df["credit_history_years"] = history[0] + history[1] / 12
    # Same definition the API uses, so the form and the training data agree.
    df["ltv"] = df["loan_amount"] / df["asset_cost"] * 100
    # Values under 300 are bureau codes for "no history / not scored", not scores.
    df["bureau_score"] = df["bureau_score"].where(df["bureau_score"] >= 300)
    df["outstanding"] = df["outstanding"].clip(lower=0)
    df["employment"] = raw["Employment.Type"].fillna("Not stated")
    df["target"] = df["loan_default"].astype(float)
    return df


def main():
    df = load()
    categories = {"employment": sorted(df["employment"].unique().tolist())}
    df["employment"] = df["employment"].map({v: i for i, v in enumerate(categories["employment"])})

    parts = {k: df[df["date"].between(a, b)] for k, (a, b) in SPLITS.items()}
    X = {k: v[FEATURES].astype(float) for k, v in parts.items()}
    y = {k: v["target"].to_numpy() for k, v in parts.items()}
    for k, v in parts.items():
        print(f"{k:11s} {len(v):>8,} loans  default rate {y[k].mean():.3f}")

    booster = lgb.train(
        {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.03, "num_leaves": 15,
         "min_data_in_leaf": 500, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
         "lambda_l2": 5.0, "seed": 42, "deterministic": True, "verbosity": -1},
        lgb.Dataset(X["train"], y["train"], categorical_feature=["employment"]),
        num_boost_round=2000,
        valid_sets=[lgb.Dataset(X["early_stop"], y["early_stop"], categorical_feature=["employment"])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    n = booster.best_iteration
    predict = lambda frame: booster.predict(frame, raw_score=True, num_iteration=n)
    ab = platt(predict(X["calibrate"]), y["calibrate"])

    logit = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                          LogisticRegression(max_iter=2000)).fit(X["train"], y["train"])
    base_ab = platt(logit.decision_function(X["calibrate"]), y["calibrate"])

    p_test = calibrated(predict(X["test"]), ab)
    p_base = calibrated(logit.decision_function(X["test"]), base_ab)
    results = {"lightgbm": metrics(y["test"], p_test), "logistic": metrics(y["test"], p_base)}
    intervals = auc_intervals(y["test"], {"lightgbm": p_test, "logistic": p_base})
    for name, m in results.items():
        print(f"{name:10s}", "  ".join(f"{k}={v:.4f}" for k, v in m.items()))
    print("95% AUC intervals", {k: [round(x, 4) for x in v] for k, v in intervals.items()})

    trees = [t["tree_structure"] for t in booster.dump_model(num_iteration=n)["tree_info"]]
    sample = X["test"].sample(100, random_state=0)
    contrib = booster.predict(sample, pred_contrib=True, num_iteration=n)
    for row, expected in zip(sample.to_numpy(), contrib):
        x = [None if math.isnan(v) else v for v in row]
        phi, base = scoring.shap_values(trees, x)
        assert np.allclose(phi + [base], expected, atol=1e-6), "SHAP mismatch"
    print("parity with LightGBM: ok (100 rows)")

    # October against the training window.
    drift = {}
    for name in [*FEATURES, "score"]:
        if name == "score":
            a, b = calibrated(predict(X["train"]), ab), p_test
        else:
            a, b = X["train"][name].to_numpy(), X["test"][name].to_numpy()
        edges = sorted(set(np.nanquantile(a, np.linspace(0.1, 0.9, 9)).tolist()))
        drift[name] = scoring.psi(scoring.shares(a.tolist(), edges, len(edges) + 1),
                                  scoring.shares(b.tolist(), edges, len(edges) + 1))

    test_contrib = booster.predict(X["test"].sample(10_000, random_state=0),
                                   pred_contrib=True, num_iteration=n)[:, :-1]
    OUT.write_text(json.dumps({
        "features": FEATURES,
        "categories": categories,
        "platt": {"a": ab[0], "b": ab[1]},
        "trees": trees,
        # A blank bureau score means "no history" and is left blank; other blanks take the median.
        "fill": {f: float(parts["train"][f].median()) for f in FEATURES
                 if f not in ("bureau_score", "employment", "ltv")},
        "score_quantiles": np.quantile(p_test, np.linspace(0, 1, 101)).tolist(),
        "report": {
            "splits": {k: {"from": a, "to": b, "n": len(parts[k]), "default_rate": float(y[k].mean())}
                       for k, (a, b) in SPLITS.items()},
            "metrics": results,
            "auc_ci": intervals,
            "reliability": reliability(y["test"], p_test),
            "importance": dict(zip(FEATURES, (np.abs(test_contrib).mean(axis=0) * ab[0]).tolist())),
            "drift": drift,
        },
    }, separators=(",", ":")))
    print("max PSI", max(drift.items(), key=lambda kv: kv[1]))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB, {n} trees)")


if __name__ == "__main__":
    main()
