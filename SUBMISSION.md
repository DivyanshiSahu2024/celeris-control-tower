# Submission text

## Title
Celeris Planning Control Tower: cleaned data, error-vs-event anomaly register, 19-month demand forecast (28.5% WAPE) and a two-part dashboard

## Description
**Problem.** Celeris Automobili Industrial sells ~600 SKUs in 6 regions. Monthly forecasts per SKU-region drive procurement, production and inventory. The ERP history (2019-01 → 2026-10) is dirty and contains a pandemic, a chip shortage, an inflation spike, a new region and EV adoption. The task: clean it, separate errors from real events, forecast unconstrained demand for 58,219 SKU-region-months (2026-11 → 2028-05), and give planners a dashboard.

**What I built (end to end, one command, 50 automated tests):**
1. **Cleaning (every fix logged in a machine-readable DQ report).** 7 date formats and impossible years repaired through Load_Timestamp, label variants (29 region / 17 channel / 2,659 SKU / 220 customer spellings → 6 / 4 / 598 / 12), 3,682 double loads (latest load wins), prices in cents / EUR / 10-packs, units inflated x10/x100, negative units, revenue that does not reconcile, zero vs missing rows, master data that contradicts transactions, macro-indicator unit and decimal-shift errors.
2. **Anomalies: errors fixed, real events modelled or excluded.** Stockout-corrected *unconstrained demand* (the stockouts file is incomplete, so unlisted Electrical Assemblies rows in the semiconductor window are estimated), ordering-cycle detection (monthly / every 2nd month / quarterly, with changes over time), COVID, strike, Red Sea timing shift, 2022 early buying, MEA ramp-up, Helios structural step. Found that the Latin-America ERP migration shows as ~27% blank units, not a volume dip. Tested events with no effect are documented as such.
3. **Forecasting.** Leakage-free direct multi-horizon features (calendar, moving holidays, lags, cycle phase, lifecycle, macro lags). Global LightGBM blended 85/15 with a cycle-aware baseline. Rolling-origin backtest (3 origins × 19-month horizon): seasonal naive 36.3% WAPE → cycle-aware 31.8% → **blend 28.5% WAPE, +0.5% bias**. Macro lead/lag analysis with stability test (PMI leads Electrical/Hydraulic/Precision by ~3 months; unstable relationships are flagged, not trusted).
4. **Expert-tier extras.** New launches via Replaces_SKU history (ramp learned from the 6 past successor pairs), EOL tapering, Orion shutdown event, P10/P50/P90 calibrated on backtest errors (out-of-sample coverage 81–82% vs 80% target), forecasts that add up exactly across the hierarchy (total / family / region / channel / BU / family-region).
5. **Dashboard (Streamlit, 5 required + 4 optional views).** Shared filters (family, SKU, region, channel, customer); history and forecast on one continuous timeline with the forecast shaded and P10–P90 bands. Views: Executive overview, Data health, Demand explorer, Anomaly monitor, Forecast & accuracy, plus macro heatmap, stockouts & lost sales, procurement plan from P90, data download. Reads only pipeline outputs.

**Honest limits.** Aggregate level swings between backtest origins (−6% / +10%) because the trend changed; the forecast shows a rebound to early 2027 driven by the PMI/orders cycle. No price pull-forward is assumed for the Jan-2027/2028 increases (history shows none without an announcement). The Orion shutdown effect is an assumption (Nexon strike analogue).

## Demo Link
<paste your deployed Streamlit URL here – see "Create the demo link" below>

## Repository URL
<paste your GitHub URL here – see "Create the repository" below>

## Source Code
Upload `celeris_source_code.zip` (≈28 MB, includes code, tests, raw data, clean data and outputs).

## Instructions to Run
Requires Python 3.12 and ~2 GB RAM.

    unzip celeris_source_code.zip -d celeris && cd celeris
    python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

    # 1) Dashboard right away (all pipeline outputs are included in the zip)
    streamlit run app/app.py                                   # opens http://localhost:8501

    # 2) Optional: regenerate everything from the raw CSVs in data/raw (about 7 minutes)
    python run_pipeline.py

    # 3) Optional: run the 50 tests
    pytest -q

Final submission file: `outputs/submission.csv` (Date, SKU_ID, Region, Units_Sold_Forecast; 58,219 rows).
Forecast with ranges: `outputs/forecast_final.csv`. Hierarchy: `outputs/forecast_hierarchy.csv`. Data-quality report: `outputs/dq_report.csv/.json`. Anomaly register: `outputs/anomaly_register.csv`.
A fresh-folder run (all derived outputs deleted, pipeline re-run) reproduces the submission byte-for-byte.

---
## Create the repository (2 minutes)
    cd celeris
    git init && git add . && git commit -m "Celeris demand forecasting & planning control tower"
    # create an empty repo on github.com, then:
    git remote add origin https://github.com/<you>/celeris-control-tower.git
    git branch -M main && git push -u origin main
(Total size is ~60 MB with raw data; every file is under GitHub's 100 MB limit.)

## Create the demo link (5 minutes, free)
1. Go to https://share.streamlit.io and sign in with GitHub → **Create app**.
2. Repository: your repo · Branch: `main` · Main file path: `app/app.py`.
3. Advanced settings → Python version **3.12**. (The app installs `app/requirements.txt`.)
4. Deploy. Paste the resulting `https://<name>.streamlit.app` URL into "Demo Link".
