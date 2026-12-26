"""Run: python test_app.py"""
from fastapi.testclient import TestClient

import scoring
from index import MODEL, app

client = TestClient(app)
good = dict(loan_amnt=8000, annual_inc=90000, dti=10, fico_range_low=760,
            home_ownership="MORTGAGE", purpose="credit_card", inq_last_6mths=0)
bad = dict(good, loan_amnt=35000, annual_inc=30000, dti=35, fico_range_low=660,
           home_ownership="RENT", purpose="small_business", inq_last_6mths=5)

a, b = (client.post("/api/predict", json=r).json() for r in (good, bad))
assert 0 < a["probability"] < b["probability"] < 1

# SHAP contributions add up to the calibrated log-odds.
import math
logit = lambda p: math.log(p / (1 - p))
for r in (a, b):
    total = logit(r["base_probability"]) + sum(c["log_odds"] for c in r["contributions"])
    assert abs(total - logit(r["probability"])) < 1e-6

assert client.post("/api/predict", json=dict(good, fico_range_low=9000)).status_code == 422
assert client.post("/api/predict", json=dict(good, int_rate=5)).status_code == 422
assert client.post("/api/predict", content=b'{"loan_amnt": NaN}',
                   headers={"content-type": "application/json"}).status_code == 422

# A blank field must behave like a typical applicant, not like zero.
blank = client.post("/api/predict", json=good).json()
assert "revol_bal" in blank["filled"]
typical = client.post("/api/predict", json=dict(good, revol_bal=MODEL["fill"]["revol_bal"])).json()
assert abs(blank["probability"] - typical["probability"]) < 1e-12

drift = client.post("/api/drift", json={"applications": [bad] * 100}).json()
assert drift["features"]["score"]["status"] == "drift"
assert scoring.psi([0.5, 0.5], [0.5, 0.5]) == 0
india = dict(loan_amount=55000, asset_cost=75000, age=34, employment="Salaried", bureau_score=750)
risky = dict(india, loan_amount=68000, age=22, employment="Self employed", bureau_score=450,
             overdue_loans=2, inquiries=4)
a, b = (client.post("/api/india/predict", json=r).json() for r in (india, risky))
assert 0 < a["probability"] < b["probability"] < 1
total = logit(a["base_probability"]) + sum(c["log_odds"] for c in a["contributions"])
assert abs(total - logit(a["probability"])) < 1e-6
assert client.post("/api/india/predict", json=dict(india, bureau_score=None)).status_code == 200
assert client.post("/api/india/predict", json=dict(india, age=12)).status_code == 422
assert client.get("/api/india/meta").status_code == 200

import monitor
batch = client.post("/api/drift", json={"applications": monitor.load("monitor/batch.csv")})
assert batch.status_code == 200
assert monitor.check(batch.json()["features"])[1] == 0
assert monitor.check({"score": {"psi": 0.3, "status": "drift"}})[1] == 1
assert client.get("/api/meta").status_code == 200
assert client.get("/").status_code == 200
print("all checks passed")
