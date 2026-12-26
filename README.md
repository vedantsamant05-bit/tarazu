# Tarazu: credit default risk, with drift monitoring

Probability of default for 36-month LendingClub loans, using only what is known at application time.

**Live demo:** https://credit-default-risk.vercel.app

## Results (out of time: loans issued in 2015, n = 283,026)

| Model | AUC | KS | Brier | Calibration error |
|---|---|---|---|---|
| LightGBM + Platt | 0.665 | 0.238 | 0.1214 | 1.14% |
| LightGBM, raw | 0.665 | 0.238 | 0.1217 | 2.03% |
| Logistic regression + Platt | 0.653 | 0.221 | 0.1222 | 1.13% |
| LendingClub interest rate (benchmark, not an input) | 0.678 | | | |

LightGBM beats the baseline by a small margin (0.012 AUC). Calibration halves its calibration error, but it still
under-predicts 2015 (13.8% predicted, 14.9% actual) because default rates kept rising after the calibration window.

95% bootstrap intervals: LightGBM 0.662–0.668, logistic 0.651–0.656, paired difference 0.010–0.013.

## Read this before trusting the table above
The main split is ordered in time but optimistic. It trains and calibrates on 2010–2014 loans, and many 36-month
outcomes from those years were not known until 2015–2017, after the test loans were issued.

The **strict test** uses only loans issued in 2010–2011, all finished by 1 January 2015 (11,773 train, 3,163 early
stopping, 8,321 calibration), then scores the same 2015 loans:

| Strict model | AUC (95% interval) | Calibration error | Mean predicted (actual 14.9%) |
|---|---|---|---|
| LightGBM | 0.626 (0.623–0.629) | 2.18% | 13.2% |
| Logistic regression | 0.626 (0.623–0.628) | 2.56% | 13.4% |

With the data that really existed at the time, **LightGBM does no better than logistic regression** at ranking.
The strict run has far less data and reuses the main model's hyperparameters, which may handicap LightGBM.
The served model is the main one.

## Design choices
- **Time split:** train 2010–2013, early stopping 2014 H1, calibration 2014 H2, test 2015. No random splits.
- **Matured loans only:** 36-month loans up to 2015 have finished within the data (ends 2018 Q4).
- **No leakage:** no grade, interest rate, instalment or repayment fields. No geography.
- **`mort_acc` removed:** it was not recorded for early vintages, and the drift monitor showed PSI 1.35.
- **No class weights**, so probabilities stay meaningful.
- **Explanations:** exact TreeSHAP, scaled by the Platt slope so contributions add up to the calibrated log-odds.
- **Drift:** PSI per input and for the score, by quarter, 2014–2018. Revolving utilisation crosses 0.25 from late 2017.
- **Light server:** `scoring.py` is pure Python, so the deployment needs only FastAPI. `train.py` asserts it matches
  LightGBM's scores and SHAP values.

The UI takes amounts in rupees and converts them at a fixed ₹92.87 per dollar (25 Dec 2026); the API stays in dollars.

Limits: the data holds accepted loans only (no reject inference), and it is a portfolio project, not a lending decision tool.

## Run
Download `accepted_2007_to_2018Q4.csv` (1.6 GB) from
[Hugging Face](https://huggingface.co/datasets/codesignal/lending-club-loan-accepted) into `data/`. Then:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements-train.txt
.venv\Scripts\python train.py
.venv\Scripts\python test_app.py
.venv\Scripts\uvicorn index:app
```

The trained model is already in `artifacts/`, so the app runs without retraining.

## Scheduled drift check
`.github/workflows/drift.yml` runs `monitor.py` every Monday. It posts `monitor/batch.csv` (1,000 applications from
2018 Q4) to the live `/api/drift`, warns about drifting inputs and fails if the model score drifts.
There is no live application stream, so the batch is static: this shows the wiring, not real monitoring.
Point it at a fresh export to use it for real.

## API
- `POST /api/predict`: probability, percentile and SHAP contributions for one application.
- `POST /api/drift`: PSI for a batch of 100–2000 applications.
- `GET /api/meta`: test metrics and quarterly monitoring. `GET /docs`: OpenAPI (local).

## Deploy (Vercel, free Hobby plan)
```powershell
npx vercel --prod
```
