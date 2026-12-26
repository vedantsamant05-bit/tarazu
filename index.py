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
A, B = MODEL["platt"]["a"], MODEL["platt"]["b"]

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


def probability(x):
    return scoring.sigmoid(A * scoring.raw_score(MODEL["trees"], x) + B)


@app.post("/api/predict")
def predict(application: Application):
    record, _ = vector(application)
    filled = [f for f, v in MODEL["fill"].items() if record[f] is None]
    record.update({f: MODEL["fill"][f] for f in filled})
    x = scoring.encode(MODEL, record)
    phi, base = scoring.shap_values(MODEL["trees"], x)
    p = probability(x)
    record["loan_to_income"] = record["loan_amnt"] / record["annual_inc"]
    # Platt scaling is linear in log-odds, so A * phi still adds up to the calibrated score.
    contributions = sorted(
        ({"feature": f, "value": record[f], "log_odds": A * v} for f, v in zip(MODEL["features"], phi)),
        key=lambda c: -abs(c["log_odds"]),
    )
    return {
        "probability": p,
        "percentile": min(bisect_right(MODEL["score_quantiles"], p), 100),
        "base_probability": scoring.sigmoid(A * base + B),
        "contributions": contributions,
        "filled": filled,
    }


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
