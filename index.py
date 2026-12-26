"""FastAPI service. Vercel picks up `app` from this file; public/ is served by its CDN."""
import json
from bisect import bisect_right
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

import scoring

ROOT = Path(__file__).parent
MODEL = json.loads((ROOT / "artifacts" / "model.json").read_text())
INDIA = json.loads((ROOT / "artifacts" / "india.json").read_text())

app = FastAPI(title="Credit default risk")


@app.exception_handler(RequestValidationError)
def invalid(request, exc):
    # Do not echo the input back: NaN is not JSON-serialisable and would turn a 422 into a 500.
    return JSONResponse({"detail": [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]}, 422)


class Application(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    loan_amnt: float = Field(ge=500, le=40_000)
    annual_inc: float = Field(ge=1_000, le=10_000_000)
    dti: float = Field(ge=0, le=100)
    fico_range_low: float = Field(ge=300, le=850)
    home_ownership: Literal["MORTGAGE", "RENT", "OWN", "OTHER"]
    purpose: str
    emp_length: Optional[float] = Field(None, ge=0, le=10)
    credit_history_years: Optional[float] = Field(None, ge=0, le=80)
    delinq_2yrs: Optional[float] = Field(None, ge=0, le=100)
    inq_last_6mths: Optional[float] = Field(None, ge=0, le=100)
    open_acc: Optional[float] = Field(None, ge=0, le=200)
    total_acc: Optional[float] = Field(None, ge=0, le=300)
    pub_rec: Optional[float] = Field(None, ge=0, le=100)
    pub_rec_bankruptcies: Optional[float] = Field(None, ge=0, le=20)
    revol_bal: Optional[float] = Field(None, ge=0, le=10_000_000)
    revol_util: Optional[float] = Field(None, ge=0, le=200)


def vector(application: Application):
    record = application.model_dump()
    # Unseen categories fall back to "other" instead of failing.
    for name, values in MODEL["categories"].items():
        if record[name] not in values:
            record[name] = "other" if "other" in values else None
    return record, scoring.encode(MODEL, record)


def probability(x, model=MODEL):
    return scoring.sigmoid(model["platt"]["a"] * scoring.raw_score(model["trees"], x) + model["platt"]["b"])


def explain(model, record):
    """Fill blanks, score one application and attribute it with SHAP."""
    filled = [f for f, v in model["fill"].items() if record[f] is None]
    record.update({f: model["fill"][f] for f in filled})
    x = scoring.encode(model, record)
    phi, base = scoring.shap_values(model["trees"], x)
    scale, offset = model["platt"]["a"], model["platt"]["b"]
    p = probability(x, model)
    if "loan_to_income" in model["features"]:
        record["loan_to_income"] = record["loan_amnt"] / record["annual_inc"]
    # Platt scaling is linear in log-odds, so scale * phi still adds up to the calibrated score.
    contributions = sorted(
        ({"feature": f, "value": record[f], "log_odds": scale * v} for f, v in zip(model["features"], phi)),
        key=lambda c: -abs(c["log_odds"]),
    )
    return {
        "probability": p,
        "percentile": min(bisect_right(model["score_quantiles"], p), 100),
        "base_probability": scoring.sigmoid(scale * base + offset),
        "contributions": contributions,
        "filled": filled,
    }


@app.post("/api/predict")
def predict(application: Application):
    return explain(MODEL, vector(application)[0])


class IndiaApplication(BaseModel):
    """Vehicle loan, amounts in rupees. bureau_score left blank means no credit history."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    loan_amount: float = Field(ge=10_000, le=1_000_000)
    asset_cost: float = Field(ge=30_000, le=2_000_000)
    age: float = Field(ge=18, le=75)
    employment: Literal["Salaried", "Self employed", "Not stated"]
    bureau_score: Optional[float] = Field(None, ge=300, le=900)
    total_loans: Optional[float] = Field(None, ge=0, le=500)
    active_loans: Optional[float] = Field(None, ge=0, le=200)
    overdue_loans: Optional[float] = Field(None, ge=0, le=50)
    outstanding: Optional[float] = Field(None, ge=0, le=100_000_000)
    monthly_emi: Optional[float] = Field(None, ge=0, le=30_000_000)
    new_loans_6m: Optional[float] = Field(None, ge=0, le=50)
    delinquent_6m: Optional[float] = Field(None, ge=0, le=30)
    inquiries: Optional[float] = Field(None, ge=0, le=50)
    credit_history_years: Optional[float] = Field(None, ge=0, le=60)


@app.post("/api/india/predict")
def predict_india(application: IndiaApplication):
    record = application.model_dump()
    record["ltv"] = record["loan_amount"] / record["asset_cost"] * 100
    return explain(INDIA, record)


@app.get("/api/india/meta")
def meta_india():
    return {"categories": INDIA["categories"], "trees": len(INDIA["trees"]), **INDIA["report"]}


class Batch(BaseModel):
    applications: list[Application] = Field(min_length=100, max_length=2000)


@app.post("/api/drift")
def drift(batch: Batch):
    """PSI of a batch of new applications against the training population."""
    rows = [vector(a)[1] for a in batch.applications]
    columns = {name: [r[i] for r in rows] for i, name in enumerate(MODEL["features"])}
    columns["score"] = [probability(r) for r in rows]
    out = {}
    for name, ref in MODEL["drift_reference"].items():
        actual = scoring.shares(columns[name], ref["edges"], len(ref["shares"]) - 1)
        value = scoring.psi(ref["shares"], actual)
        out[name] = {"psi": value, "status": "stable" if value < 0.1 else "watch" if value < 0.25 else "drift"}
    return {"n": len(rows), "features": out}


@app.get("/api/meta")
def meta():
    return {"categories": MODEL["categories"], "trees": len(MODEL["trees"]),
            "score_quantiles": MODEL["score_quantiles"], **MODEL["report"]}


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "public" / "index.html")


@app.get("/logo.svg", include_in_schema=False)
def logo():
    return FileResponse(ROOT / "public" / "logo.svg")
